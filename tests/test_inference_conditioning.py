"""Behavioral tests for ordered reference-image inference conditioning."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from mirai.config.schema import ConfigError, InferenceConfig, TrainingConfig
from mirai.core.inference.conditioning import (
    AUDIO_TO_VIDEO,
    IMAGE_TO_VIDEO,
    TEXT_TO_IMAGE,
    VIDEO_TO_VIDEO,
    InferenceConditioningRequest,
)
from mirai.core.models.providers import FamilyGenerationDefaults, ModelFamilyProvider

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_reference_images_config_accepts_ordered_lists_and_tuples() -> None:
    cfg = TrainingConfig.from_dict(
        {"inference": {"reference_images": ["first.png", "second.png"]}}
    )
    assert cfg.inference.reference_images == ["first.png", "second.png"]

    tuple_cfg = TrainingConfig.from_dict(
        {"inference": {"reference_images": ("first.png", "second.png")}}
    )
    assert tuple_cfg.inference.reference_images == ["first.png", "second.png"]


def test_stage_vae_after_denoiser_config_parses_default_off() -> None:
    assert not TrainingConfig.from_dict({}).inference.stage_vae_after_denoiser
    cfg = TrainingConfig.from_dict(
        {"inference": {"stage_vae_after_denoiser": True}}
    )
    assert cfg.inference.stage_vae_after_denoiser


@pytest.mark.parametrize(
    "value",
    (
        "first.png",
        None,
        ["first.png", 3],
        ["first.png", ""],
        ["first.png", "   "],
    ),
)
def test_reference_images_config_rejects_invalid_entries(value) -> None:
    with pytest.raises(ConfigError, match="reference_images"):
        TrainingConfig.from_dict({"inference": {"reference_images": value}})


@pytest.mark.parametrize("task", ("text_to_image", "audio_to_video"))
def test_reference_images_config_rejects_unsupported_tasks(task) -> None:
    with pytest.raises(ConfigError, match="reference_images"):
        TrainingConfig.from_dict(
            {
                "inference": {
                    "task": task,
                    "reference_images": ["reference.png"],
                }
            }
        )


def test_conditioning_reference_images_are_coerced_and_preserve_order() -> None:
    request = InferenceConditioningRequest(
        reference_images=["first.png", "second.png"]
    ).validate()
    assert request.reference_images == ("first.png", "second.png")


@pytest.mark.parametrize("value", ("first.png", b"first.png", None, 3))
def test_conditioning_reference_images_reject_non_sequence_values(value) -> None:
    with pytest.raises(ValueError, match="reference_images"):
        InferenceConditioningRequest(reference_images=value).validate()


@pytest.mark.parametrize("entry", ("", "   ", b"", None))
def test_conditioning_reference_images_reject_empty_entries(entry) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        InferenceConditioningRequest(reference_images=(entry,)).validate()


@pytest.mark.parametrize(
    ("task", "kwargs"),
    (
        (TEXT_TO_IMAGE, {"frame_count": 1}),
        (AUDIO_TO_VIDEO, {"input_audio": object()}),
    ),
)
def test_conditioning_reference_images_are_task_scoped(task, kwargs) -> None:
    with pytest.raises(ValueError, match="reference_images"):
        InferenceConditioningRequest(
            task=task,
            reference_images=("reference.png",),
            **kwargs,
        ).validate()


def test_conditioning_reference_images_support_video_tasks() -> None:
    assert InferenceConditioningRequest(
        task="t2v", reference_images=("reference.png",)
    ).validate().reference_images == ("reference.png",)
    assert InferenceConditioningRequest(
        task="i2v",
        input_image=object(),
        reference_images=("reference.png",),
    ).validate().reference_images == ("reference.png",)
    assert InferenceConditioningRequest(
        task="v2v",
        input_video=object(),
        reference_images=("reference.png",),
    ).validate().reference_images == ("reference.png",)


def test_video_to_video_still_rejects_input_image_with_reference_images() -> None:
    with pytest.raises(ValueError, match="does not accept input_image"):
        InferenceConditioningRequest(
            task=VIDEO_TO_VIDEO,
            input_video=object(),
            input_image=object(),
            reference_images=("reference.png",),
        ).validate()


class _ReferencePipeline:
    def __init__(self) -> None:
        self.refine_requests: list[dict] = []
        self.refine_calls: list[dict] = []
        self.events: list[str] = []

    def release_base_transformer(self) -> None:
        self.events.append("release_base")

    def validate_refinement_request(self, request, *, frames, height, width):
        _ = (frames, height, width)
        self.refine_requests.append(dict(request))
        return {**request, "resolved": True}

    def refine_inference_latent(self, *, base_latent, **kwargs):
        self.refine_calls.append(kwargs)
        return base_latent


def _reference_config(reference_images=()) -> TrainingConfig:
    return TrainingConfig.from_dict(
        {
            "model": {"type": "reference-session-test", "path": "./models/reference"},
            "inference": {"reference_images": list(reference_images)},
        }
    )


def _reference_provider(max_reference_images: int = 2) -> ModelFamilyProvider:
    return ModelFamilyProvider(
        model_type="reference-session-test",
        native=True,
        sparse_moe=True,
        max_reference_images=max_reference_images,
        inference_tasks=("text_to_video", "image_to_video", "video_to_video"),
    )


def _bare_session(cfg: TrainingConfig, pipeline: _ReferencePipeline):
    from mirai.core.inference.session import InferenceSession

    session = object.__new__(InferenceSession)
    session.pipeline = pipeline
    session.cfg = cfg
    session.use_native = True
    session.inference_mode = "native"
    session.runtime_policy_notes = []
    session.checkpoint = ""
    session.adapter = ""
    session.lora_scale = 1.0
    session.effective_scale = 1.0
    session.lora_format = ""
    session.merge = False
    session._forward_fn = None
    session._expert_feature_cache = None
    session._compute_device = torch.device("cpu")
    session._compute_dtype = torch.float32
    session._base_placement_dirty = False
    session._residency_strategy = ""
    session._paged_arena_bytes = 0
    session._paged_residency_bytes = 0
    session._stage_text_encoder_before_denoiser = False
    session._stage_vae_after_denoiser = False
    session._place_on_device = False
    session._place_fn = None
    return session


@contextlib.contextmanager
def _patched_generation(provider: ModelFamilyProvider, captured: list):
    import mirai.core.inference.session as session_module

    def fake_native_denoise_loop(**kwargs):
        captured.append(kwargs["conditioning"])
        return torch.zeros(1), {}

    def fake_decode_media(**kwargs):
        pipeline = kwargs["pipeline"]
        if hasattr(pipeline, "events"):
            pipeline.events.append("decode")
        return Path(kwargs["out_path"]).with_suffix(".mp4")

    with (
        mock.patch.object(
            session_module,
            "get_model_family_provider",
            return_value=provider,
        ),
        mock.patch.object(session_module, "runtime_policy_summary", return_value={}),
        mock.patch.object(
            session_module,
            "decode_pipeline_media",
            side_effect=fake_decode_media,
        ),
        mock.patch(
            "mirai.core.training.preview.preview.run_native_denoise_loop",
            side_effect=fake_native_denoise_loop,
        ),
    ):
        yield


@pytest.mark.parametrize(
    ("configured", "expected"),
    (
        ([], ()),
        (["first.png"], ("first.png",)),
        (["first.png", "second.png"], ("first.png", "second.png")),
    ),
)
def test_config_reference_images_flow_in_order_to_conditioning(
    tmp_path, configured, expected
) -> None:
    pipeline = _ReferencePipeline()
    session = _bare_session(_reference_config(configured), pipeline)
    captured: list = []
    with _patched_generation(_reference_provider(), captured):
        session.generate(prompt="a moving object", out_path=tmp_path / "out.mp4")
    assert len(captured) == 1
    assert captured[0].reference_images == expected


def test_session_reference_images_none_inherits_and_empty_sequence_clears(tmp_path) -> None:
    pipeline = _ReferencePipeline()
    session = _bare_session(
        _reference_config(["config-first.png", "config-second.png"]), pipeline
    )
    captured: list = []
    with _patched_generation(_reference_provider(), captured):
        session.generate(prompt="inherit", out_path=tmp_path / "inherit.mp4")
        session.generate(
            prompt="clear",
            out_path=tmp_path / "clear.mp4",
            reference_images=[],
        )
        session.generate(
            prompt="override",
            out_path=tmp_path / "override.mp4",
            reference_images=("cli-first.png", "cli-second.png"),
        )
    assert [request.reference_images for request in captured] == [
        ("config-first.png", "config-second.png"),
        (),
        ("cli-first.png", "cli-second.png"),
    ]


def test_session_reference_images_enforce_provider_cap_before_denoise(tmp_path) -> None:
    pipeline = _ReferencePipeline()
    session = _bare_session(_reference_config(), pipeline)
    captured: list = []
    with _patched_generation(_reference_provider(max_reference_images=2), captured):
        with pytest.raises(ValueError, match="at most 2 reference images"):
            session.generate(
                prompt="too many",
                out_path=tmp_path / "too-many.mp4",
                reference_images=("first.png", "second.png", "third.png"),
            )
    assert captured == []

    with _patched_generation(_reference_provider(max_reference_images=0), captured):
        with pytest.raises(ValueError, match="at most 0 reference images"):
            session.generate(
                prompt="unsupported",
                out_path=tmp_path / "unsupported.mp4",
                reference_images=("first.png",),
            )
    assert captured == []


def test_session_reference_images_reject_empty_entries_before_denoise(tmp_path) -> None:
    pipeline = _ReferencePipeline()
    session = _bare_session(_reference_config(), pipeline)
    captured: list = []
    with _patched_generation(_reference_provider(), captured):
        with pytest.raises(ValueError, match="non-empty"):
            session.generate(
                prompt="empty reference",
                out_path=tmp_path / "empty.mp4",
                reference_images=("   ",),
            )
    assert captured == []


def test_session_v2v_carries_input_video_and_reference_images(tmp_path) -> None:
    pipeline = _ReferencePipeline()
    session = _bare_session(_reference_config(), pipeline)
    captured: list = []
    with _patched_generation(_reference_provider(), captured):
        session.generate(
            prompt="preserve the subject",
            out_path=tmp_path / "v2v.mp4",
            task="video_to_video",
            input_video="source.mp4",
            reference_images=("first.png", "second.png"),
        )
    assert len(captured) == 1
    assert captured[0].task == VIDEO_TO_VIDEO
    assert captured[0].input_video == "source.mp4"
    assert captured[0].reference_images == ("first.png", "second.png")


def test_empty_refine_mapping_requests_family_default_refiner(tmp_path) -> None:
    pipeline = _ReferencePipeline()
    session = _bare_session(_reference_config(), pipeline)
    captured: list = []
    with _patched_generation(_reference_provider(), captured):
        payload = session.generate(
            prompt="refine with defaults",
            out_path=tmp_path / "refined.mp4",
            refine={},
        )
    assert pipeline.refine_requests == [{}]
    assert len(pipeline.refine_calls) == 1
    assert payload["refined"] is True
    assert payload["refiner"]["resolved"] is True


def test_stage_vae_releases_denoiser_before_decode_and_leaves_placement_dirty(tmp_path) -> None:
    pipeline = _ReferencePipeline()
    session = _bare_session(_reference_config(), pipeline)
    session._stage_vae_after_denoiser = True
    captured: list = []
    with _patched_generation(_reference_provider(), captured):
        session.generate(prompt="stage decode", out_path=tmp_path / "staged.mp4")
    assert pipeline.events == ["release_base", "decode"]
    assert session._base_placement_dirty is True

    pipeline.events.clear()
    session._stage_vae_after_denoiser = False
    session._base_placement_dirty = False
    with _patched_generation(_reference_provider(), captured):
        session.generate(prompt="default decode", out_path=tmp_path / "default.mp4")
    assert pipeline.events == ["decode"]


def _load_infer_module():
    spec = importlib.util.spec_from_file_location(
        "mirai_infer_reference_conditioning_test",
        REPO_ROOT / "scripts" / "infer.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeCliSession:
    def __init__(self) -> None:
        self.cfg = SimpleNamespace(
            inference=InferenceConfig(),
            model=SimpleNamespace(
                type="reference-cli-test",
                params=SimpleNamespace(
                    inference_routing_telemetry=False,
                    inference_routing_telemetry_layer_stride=1,
                ),
            )
        )
        self.generate_calls: list[dict] = []

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return {"status": "ok", "output_path": str(kwargs["out_path"])}

    def close(self) -> None:
        pass


def test_cli_reference_image_flags_preserve_order_and_omission_means_inherit(tmp_path) -> None:
    infer = _load_infer_module()
    fake_session = _FakeCliSession()
    argv = [
        "infer.py",
        "--config",
        str(tmp_path / "config.toml"),
        "--prompt",
        "a moving object",
        "--out",
        str(tmp_path / "out.mp4"),
        "--reference-image",
        "first.png",
        "--reference-image",
        "second.png",
    ]
    with (
        mock.patch.object(
            infer.InferenceSession,
            "from_config",
            return_value=fake_session,
        ),
        mock.patch.object(
            infer,
            "resolve_family_generation_defaults",
            return_value=FamilyGenerationDefaults(),
        ),
        mock.patch.object(sys, "argv", argv),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        assert infer.main() == 0
    assert fake_session.generate_calls[0]["reference_images"] == (
        "first.png",
        "second.png",
    )

    inherited_session = _FakeCliSession()
    argv = [
        "infer.py",
        "--config",
        str(tmp_path / "config.toml"),
        "--prompt",
        "a moving object",
        "--out",
        str(tmp_path / "out.mp4"),
    ]
    with (
        mock.patch.object(
            infer.InferenceSession,
            "from_config",
            return_value=inherited_session,
        ),
        mock.patch.object(
            infer,
            "resolve_family_generation_defaults",
            return_value=FamilyGenerationDefaults(),
        ),
        mock.patch.object(sys, "argv", argv),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        assert infer.main() == 0
    assert inherited_session.generate_calls[0]["reference_images"] is None
    assert inherited_session.generate_calls[0]["preserve_input_audio"] is False
