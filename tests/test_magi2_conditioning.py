from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from mirai.core.inference.conditioning import InferenceConditioningRequest
from mirai.core.models.magi2_preview.conditioning import Magi2ImageReferences, reference_pixels
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
from mirai.core.training.preview.preview import run_native_denoise_loop


def test_magi2_reference_pixels_align_and_letterbox():
    image = Image.new("RGB", (101, 51), (255, 0, 0))
    square = reference_pixels(image, mode="square", long_edge=96)
    original = reference_pixels(image, mode="original", long_edge=96)
    assert square.shape == (1, 3, 1, 320, 320)
    assert original.shape == (1, 3, 1, 48, 96)
    assert square[0, :, 0, 0, 0].tolist() == [1, 1, 1]
    assert square[0, :, 0, 160, 160].tolist() == [1, -1, -1]


def test_magi2_structured_and_plain_reference_prompts():
    references = Magi2ImageReferences(torch.empty(1, 1), torch.empty(0))
    assert references.figure_labels == ["<Figure 1>"]
    assert references.augment_prompt(' {"scene": "river"}') == (
        '{"scene": "river", "reference_layer": ["The first frame refers to <Figure 1>"]}'
    )
    assert references.augment_prompt("A stream").startswith("A stream\nreference_layer:")


def test_magi2_wan_encoder_constructs_on_the_requested_device(monkeypatch):
    from mirai.vendors.magi2_preview.model import vae2_2

    class ReferenceVae:
        def __init__(self, *, vae_pth, device):
            assert vae_pth == "snapshot.pth"
            assert device == "cpu"
            self.vae = torch.nn.Linear(1, 1)

        def to(self, dtype):
            self.vae.to(dtype)
            return self

    monkeypatch.setattr(vae2_2, "Wan2_2_VAE", ReferenceVae)
    vae = vae2_2.get_vae2_2("snapshot.pth", device="cpu", weight_dtype=torch.float32)
    assert next(vae.vae.parameters()).device.type == "cpu"


def test_magi2_reference_encoder_runs_eager_without_changing_other_vae_instances(monkeypatch):
    from functools import wraps

    from mirai.vendors.magi2_preview.model import vae2_2

    def compiled(function):
        @wraps(function)
        def forward(*args, **kwargs):
            raise RuntimeError("Compiled forward must not run for a reference image.")

        return forward

    class Encoder(torch.nn.Module):
        @compiled
        def forward(self, value):
            return value + 1

    class ReferenceVae:
        def __init__(self, **_):
            self.vae = torch.nn.Sequential(Encoder())

        def to(self, dtype):
            return self

    monkeypatch.setattr(vae2_2, "Wan2_2_VAE", ReferenceVae)
    eager = vae2_2.get_vae2_2("snapshot.pth", device="cpu", eager=True)
    assert eager.vae(torch.zeros(1)).item() == 1
    with pytest.raises(RuntimeError, match="Compiled forward"):
        vae2_2.get_vae2_2("snapshot.pth", device="cpu").vae(torch.zeros(1))


@pytest.fixture
def native_pipeline(tmp_path, monkeypatch):
    from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig, EvaluationConfig
    from mirai.vendors.magi2_preview.model import vae2_2
    from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy

    vae = tmp_path / "vae"
    vae.mkdir()
    (vae / "Wan2.2_VAE.pth").touch()
    pipeline = object.__new__(Magi2PreviewPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.model_config = SimpleNamespace(path=tmp_path)
    pipeline.options = SimpleNamespace(audio_tokens=3)
    pipeline._refine_settings = None
    pipeline._block_swap_manager = None
    evaluation = EvaluationConfig(
        use_ref_for_uncond=True, use_cfg_trick=False,
        data_proxy_config=DataProxyConfig(time_channel_dim=64),
    )
    pipeline.runtime_config = SimpleNamespace(evaluation_config=evaluation)
    pipeline.data_proxy = Magi2DataProxy(evaluation.data_proxy_config)

    calls = []
    packed_calls = []
    encoded_prompts = []

    def predict(tokens, coords, modalities, handler, times):
        packed_calls.append((tokens.clone(), coords.clone(), modalities.clone(), times.clone()))
        return torch.zeros_like(tokens[:, :64])

    class Denoiser(torch.nn.Module):
        forward = staticmethod(predict)

        def forward_pair(self, first, second):
            return self(*first), self(*second)

    pipeline.transformer = Denoiser()
    pipeline._text_encoder = SimpleNamespace(
        get_target_token_indices=lambda prompt, label: [1, 2] if label in prompt else [],
    )
    pipeline.load_text_encoder = lambda **_: calls.append("text")
    pipeline.offload_text_encoder = lambda: calls.append("offload")

    def encode_prompt(prompt, **_):
        encoded_prompts.append(prompt)
        return torch.arange(0, 3 * 64, dtype=torch.float32).view(1, 3, 64)

    def encode_pixels(pixels):
        calls.append("vae")
        return torch.full((1, 48, 1, pixels.shape[-2] // 16, pixels.shape[-1] // 16), 0.5)

    pipeline.encode_prompt = encode_prompt
    monkeypatch.setattr(vae2_2, "get_vae2_2", lambda *_, **__: SimpleNamespace(encode=encode_pixels))
    return pipeline, calls, packed_calls, encoded_prompts


def sample(pipeline, request, **extra):
    return run_native_denoise_loop(
        pipeline=pipeline, conditioning=request, prompt="A stream", negative_prompt="low detail",
        seed=12, step=0, cfg_scale=5.0, denoise_steps=2, scheduler="unipc", solver_name="unipc",
        frame_count=request.frame_count, height=request.height, width=request.width, **extra,
    )[0]


@pytest.mark.parametrize("cfg_mode", ["batched", "paired"])
def test_magi2_i2v_reaches_the_real_sampler_and_proxy(native_pipeline, tmp_path, cfg_mode):
    pipeline, calls, packed, prompts = native_pipeline
    path = tmp_path / "first.png"
    Image.new("RGB", (64, 32)).save(path)
    request = InferenceConditioningRequest(task="i2v", input_image=path, frame_count=57, height=32, width=64)

    @contextmanager
    def conditioning_scope():
        calls.append("release denoiser")
        yield
        calls.append("place denoiser")

    result = sample(
        pipeline, request, cfg_mode=cfg_mode,
        conditioning_scope=conditioning_scope, compute_device=torch.device("cpu"),
    )
    assert calls == ["release denoiser", "vae", "text", "offload", "place denoiser"]
    assert prompts == ["A stream\nreference_layer: The first frame refers to <Figure 1>", "low detail"]
    assert result.shape == (48, 8, 2, 4)
    assert torch.isfinite(result).all()
    for tokens, _, _, _ in packed:
        figure_token = torch.arange(96, 160, dtype=tokens.dtype)
        copies = 2 if cfg_mode == "batched" else 1
        assert (tokens == figure_token).all(dim=1).sum().item() == copies
        assert (tokens[:, :48] == 0.5).all(dim=1).sum().item() == 8 * copies

    calls.clear()
    packed.clear()
    prompts.clear()
    baseline = InferenceConditioningRequest(frame_count=57, height=32, width=64)
    sample(pipeline, baseline, cfg_mode=cfg_mode, compute_device=torch.device("cpu"))
    assert calls == ["text", "offload"]
    assert prompts == ["A stream", "low detail"]
    assert all(not (tokens[:, :48] == 0.5).all(dim=1).any() for tokens, *_ in packed)


def test_magi2_i2v_rejects_audio_before_encoding(native_pipeline):
    pipeline, calls, _, _ = native_pipeline
    request = InferenceConditioningRequest(task="i2v", input_image="image.png", input_audio="audio.wav")
    with pytest.raises(ValueError, match="without external audio"):
        pipeline.prepare_inference_conditioning(request.validate(), device="cpu", generator=torch.Generator())
    assert calls == []


def test_magi2_encode_image_references_releases_cuda_cache_and_rejects_empty(tmp_path, monkeypatch):
    from mirai.core.models.magi2_preview.conditioning import encode_image_references
    from mirai.vendors.magi2_preview.model import vae2_2

    vae_path = tmp_path / "Wan2.2_VAE.pth"
    vae_path.touch()

    with pytest.raises(ValueError, match="at least one reference image"):
        encode_image_references([], vae_path=vae_path, mode="square", long_edge=320, device="cpu")

    emptied = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    monkeypatch.setattr(
        vae2_2,
        "get_vae2_2",
        lambda *_, **__: SimpleNamespace(
            encode=lambda pixels: torch.zeros((1, 48, 1, pixels.shape[-2] // 16, pixels.shape[-1] // 16))
        ),
    )

    refs = encode_image_references(
        [Image.new("RGB", (64, 32))], vae_path=vae_path, mode="original", long_edge=64, device="cpu"
    )
    assert refs.features.shape == (1, 1, 48, 1, 2, 4)
    assert emptied == [True]
