"""Contracts for default-off V2V input-audio preservation."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import mirai.core.inference.session as session_module
from mirai.config.loader import load_config
from mirai.config.schema import ConfigError, InferenceConfig, MemoryConfig, TrainingConfig
from mirai.core.inference.session import InferenceSession, _remux_input_audio
from mirai.core.models.providers import FamilyGenerationDefaults


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stream_disk_direct_shards_schema_validation() -> None:
    assert MemoryConfig().stream_disk_direct_shards is False
    assert MemoryConfig(
        stream_disk_direct_shards=True,
        weight_residency_strategy="stream_disk",
    ).stream_disk_direct_shards is True

    with pytest.raises(
        ConfigError,
        match="memory.stream_disk_direct_shards=true requires "
        "memory.weight_residency_strategy='stream_disk'",
    ):
        MemoryConfig(
            stream_disk_direct_shards=True,
            weight_residency_strategy="disabled",
        )
    with pytest.raises(ConfigError, match="stream_disk_direct_shards must be a boolean"):
        MemoryConfig(stream_disk_direct_shards=1, weight_residency_strategy="stream_disk")


def test_preserve_input_audio_schema_validation() -> None:
    assert InferenceConfig().preserve_input_audio is False
    assert InferenceConfig(preserve_input_audio=True).preserve_input_audio is True
    with pytest.raises(ConfigError, match="preserve_input_audio must be a boolean"):
        InferenceConfig(preserve_input_audio=1)


def test_new_keys_parse_through_from_dict_and_load_config(tmp_path: Path) -> None:
    payload = {
        "inference": {"preserve_input_audio": True},
        "memory": {
            "weight_residency_strategy": "stream_disk",
            "stream_disk_direct_shards": True,
        },
    }
    cfg = TrainingConfig.from_dict(payload)
    assert cfg.inference.preserve_input_audio is True
    assert cfg.memory.stream_disk_direct_shards is True

    path = tmp_path / "config.toml"
    path.write_text(
        "[inference]\n"
        "preserve_input_audio = true\n\n"
        "[memory]\n"
        "weight_residency_strategy = \"stream_disk\"\n"
        "stream_disk_direct_shards = true\n",
        encoding="utf-8",
    )
    loaded = load_config(path)
    assert loaded.inference.preserve_input_audio is True
    assert loaded.memory.stream_disk_direct_shards is True

    with pytest.raises(ConfigError, match="preserve_input_audio must be a boolean"):
        TrainingConfig.from_dict({"inference": {"preserve_input_audio": 1}})
    with pytest.raises(ConfigError, match="requires memory.weight_residency_strategy='stream_disk'"):
        TrainingConfig.from_dict({"memory": {"stream_disk_direct_shards": True}})


def test_vidu_disk_stream_config_loads_new_defaults() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "vidu_s3" / "inference_editing_pro_disk_stream_32gb_96gb_ram.toml")
    assert cfg.memory.weight_residency_strategy == "stream_disk"
    assert cfg.memory.stream_disk_direct_shards is True
    assert cfg.inference.preserve_input_audio is False


def _completed(command: list[str], returncode: int, *, stdout: str = "", stderr: str = ""):
    return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr=stderr)


def _install_media_tool_mock(
    monkeypatch: pytest.MonkeyPatch,
    *,
    source_has_audio: bool,
    ffprobe_available: bool = True,
    remux_returncode: int = 0,
    video_duration: str = "1.500000",
) -> list[list[str]]:
    calls: list[list[str]] = []

    def which(name: str):
        if name == "ffmpeg":
            return "ffmpeg"
        if name == "ffprobe" and ffprobe_available:
            return "ffprobe"
        return None

    def run(command, *, check=False, capture_output=False, text=False):
        del check, capture_output, text
        argv = [str(part) for part in command]
        calls.append(argv)
        if argv[0] == "ffprobe":
            if "stream=duration" in argv or "format=duration" in argv:
                return _completed(argv, 0, stdout=f"{video_duration}\n")
            return _completed(
                argv,
                0,
                stdout="audio\n" if source_has_audio else "",
            )
        if len(argv) > 1 and argv[1] == "-i":
            stderr = (
                "Input #0, mov,mp4:\n"
                "  Duration: 00:00:01.50, start: 0.000000\n"
                "  Stream #0:0: Video: h264\n  Stream #0:1: Audio: aac\n"
                if source_has_audio
                else "Input #0, mov,mp4:\n  Duration: 00:00:01.50, start: 0.000000\n  Stream #0:0: Video: h264\n"
            )
            return _completed(argv, 1, stderr=stderr)
        Path(argv[-1]).write_bytes(b"remuxed-video")
        return _completed(argv, remux_returncode, stderr="remux failed" if remux_returncode else "")

    monkeypatch.setattr(session_module.shutil, "which", which)
    monkeypatch.setattr(session_module.subprocess, "run", run)
    return calls


def test_remux_input_audio_copies_source_audio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    video = tmp_path / "generated.mp4"
    source = tmp_path / "source.mp4"
    video.write_bytes(b"generated-video")
    source.write_bytes(b"source-video")
    calls = _install_media_tool_mock(monkeypatch, source_has_audio=True)

    assert _remux_input_audio(video, source) is True

    audio_probe, duration_probe, remux = calls
    assert audio_probe == [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        str(source),
    ]
    assert duration_probe == [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=duration",
        "-of",
        "csv=p=0",
        str(video),
    ]
    assert remux[:-1] == [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-t",
        "1.500000",
    ]
    assert "-shortest" not in remux
    tmp_out = Path(remux[-1])
    assert tmp_out.parent == video.parent
    assert tmp_out.name.startswith(f".{video.stem}.audioremux.")
    assert tmp_out.suffix == video.suffix
    assert video.read_bytes() == b"remuxed-video"
    assert not tmp_out.exists()


def test_remux_input_audio_soft_skips_source_without_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "generated.mp4"
    source = tmp_path / "source.mp4"
    video.write_bytes(b"generated-video")
    source.write_bytes(b"source-video")
    calls = _install_media_tool_mock(monkeypatch, source_has_audio=False)

    assert _remux_input_audio(video, source) is False

    assert len(calls) == 1
    assert calls[0][0] == "ffprobe"
    assert video.read_bytes() == b"generated-video"


def test_remux_input_audio_uses_ffmpeg_probe_when_ffprobe_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "generated.mp4"
    source = tmp_path / "source.mp4"
    video.write_bytes(b"generated-video")
    source.write_bytes(b"not-a-real-container")
    calls = _install_media_tool_mock(
        monkeypatch,
        source_has_audio=True,
        ffprobe_available=False,
    )

    assert _remux_input_audio(video, source) is True

    assert calls[0][:3] == ["ffmpeg", "-i", str(source)]
    assert any("-map" in part for part in calls[-1])
    assert video.read_bytes() == b"remuxed-video"


def test_remux_input_audio_missing_ffmpeg_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(session_module.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        _remux_input_audio(tmp_path / "generated.mp4", tmp_path / "source.mp4")


def test_remux_input_audio_corrupt_source_fails_closed_without_ffprobe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "generated.mp4"
    source = tmp_path / "corrupt.mp4"
    video.write_bytes(b"generated-video")
    source.write_bytes(b"corrupt")

    def which(name: str):
        return "ffmpeg" if name == "ffmpeg" else None

    def run(command, *, check=False, capture_output=False, text=False):
        del check, capture_output, text
        argv = [str(part) for part in command]
        return _completed(argv, 1, stderr="Invalid data found when processing input\n")

    monkeypatch.setattr(session_module.shutil, "which", which)
    monkeypatch.setattr(session_module.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="ffmpeg input audio probe failed"):
        _remux_input_audio(video, source)


def test_remux_input_audio_failure_cleans_temporary_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "generated.mp4"
    source = tmp_path / "source.mp4"
    video.write_bytes(b"generated-video")
    source.write_bytes(b"source-video")
    _install_media_tool_mock(monkeypatch, source_has_audio=True, remux_returncode=2)

    with pytest.raises(RuntimeError, match="ffmpeg input audio remux failed: remux failed"):
        _remux_input_audio(video, source)

    assert video.read_bytes() == b"generated-video"
    assert not video.with_name(f".{video.stem}.audioremux.tmp{video.suffix}").exists()


class _AudioRemuxProvider:
    model_type = "audio_remux_test"
    inference_tasks = ("video_to_video",)
    max_reference_images = 0

    @staticmethod
    def generation_defaults():
        return FamilyGenerationDefaults()

    @staticmethod
    def validate_inference_prompt_rewriter(_name: str) -> None:
        return None

    @staticmethod
    def supports_inference_task(task: str) -> bool:
        return task == "video_to_video"

    @staticmethod
    def supports_batched_cfg_inference() -> bool:
        return False


def _decode_only_session(*, preserve_input_audio: bool) -> InferenceSession:
    session = object.__new__(InferenceSession)
    session.pipeline = object()
    session.cfg = SimpleNamespace(
        model=SimpleNamespace(type="audio_remux_test"),
        inference=InferenceConfig(
            task="video_to_video",
            preserve_input_audio=preserve_input_audio,
        ),
        memory=MemoryConfig(),
    )
    session.use_native = True
    session.inference_mode = "native"
    session.checkpoint = ""
    session.adapter = ""
    session.lora_scale = 1.0
    session.effective_scale = 1.0
    session.lora_format = ""
    session.merge = False
    session.runtime_policy_notes = []
    session._forward_fn = None
    session._expert_feature_cache = None
    session._compute_device = torch.device("cpu")
    session._compute_dtype = torch.float32
    session._residency_strategy = ""
    session._base_placement_dirty = False
    session._paged_arena_bytes = 0
    session._stage_text_encoder_before_denoiser = False
    session._stage_vae_after_denoiser = False
    return session


def _run_decode_only_generate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    config_value: bool,
    explicit_value: bool | None,
    input_video,
) -> dict:
    session = _decode_only_session(preserve_input_audio=config_value)
    latent = tmp_path / "latent.pt"
    torch.save(torch.zeros(1), latent)
    out_path = tmp_path / "output.mp4"

    def decode_media(*, pipeline, pred, out_path, task, fps):
        del pipeline, pred, task, fps
        media_path = Path(out_path).with_suffix(".mp4")
        media_path.write_bytes(b"generated-video")
        return media_path

    monkeypatch.setattr(session_module, "decode_pipeline_media", decode_media)
    monkeypatch.setattr(session_module, "runtime_policy_summary", lambda _cfg: {})
    monkeypatch.setattr(
        session_module,
        "get_model_family_provider",
        lambda _model_type: _AudioRemuxProvider(),
    )
    return session.generate(
        prompt="prompt",
        negative_prompt="",
        out_path=out_path,
        input_video=input_video,
        decode_latent=str(latent),
        preserve_input_audio=explicit_value,
        frames=2,
        height=8,
        width=8,
        steps=1,
        fps=24.0,
    )


def test_generate_default_never_probes_or_reports_audio_preservation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-video")

    def forbidden_which(_name: str):
        raise AssertionError("media tools must not be probed while disabled")

    monkeypatch.setattr(session_module.shutil, "which", forbidden_which)
    payload = _run_decode_only_generate(
        monkeypatch,
        tmp_path,
        config_value=False,
        explicit_value=None,
        input_video=str(source),
    )

    assert payload["video_written"] is True
    assert "audio_preserved" not in payload
    assert (tmp_path / "output.mp4").read_bytes() == b"generated-video"


@pytest.mark.parametrize(
    ("config_value", "explicit_value"),
    [(True, None), (False, True)],
)
def test_generate_preserves_input_audio_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_value: bool,
    explicit_value: bool | None,
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-video")
    calls = _install_media_tool_mock(monkeypatch, source_has_audio=True)

    payload = _run_decode_only_generate(
        monkeypatch,
        tmp_path,
        config_value=config_value,
        explicit_value=explicit_value,
        input_video=str(source),
    )

    assert payload["audio_preserved"] is True
    assert (tmp_path / "output.mp4").read_bytes() == b"remuxed-video"
    assert calls[0][0] == "ffprobe"
    remux = calls[-1]
    assert remux[0] == "ffmpeg"
    assert remux[1:3] == ["-y", "-loglevel"]
    for token in ("-c:v", "copy", "-c:a", "-t", "-map"):
        assert token in remux
    assert "-shortest" not in remux


def test_generate_soft_skips_source_without_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-video")
    calls = _install_media_tool_mock(monkeypatch, source_has_audio=False)

    payload = _run_decode_only_generate(
        monkeypatch,
        tmp_path,
        config_value=True,
        explicit_value=None,
        input_video=source,
    )

    assert payload["audio_preserved"] is False
    assert len(calls) == 1
    assert calls[0][0] == "ffprobe"
    assert (tmp_path / "output.mp4").read_bytes() == b"generated-video"


def test_generate_missing_ffmpeg_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-video")
    monkeypatch.setattr(session_module.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError, match="ffmpeg is required"):
        _run_decode_only_generate(
            monkeypatch,
            tmp_path,
            config_value=True,
            explicit_value=None,
            input_video=str(source),
        )


def test_generate_skips_tensor_input_video_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def forbidden_which(_name: str):
        raise AssertionError("tensor input has no source file to probe")

    monkeypatch.setattr(session_module.shutil, "which", forbidden_which)
    payload = _run_decode_only_generate(
        monkeypatch,
        tmp_path,
        config_value=True,
        explicit_value=None,
        input_video=torch.zeros(1, 3, 2, 8, 8),
    )

    assert payload["audio_preserved"] is False
    assert (tmp_path / "output.mp4").read_bytes() == b"generated-video"


def _load_infer_cli_module():
    spec = importlib.util.spec_from_file_location("mirai_infer_cli", REPO_ROOT / "scripts" / "infer.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_infer_cli_preserve_input_audio_flag_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_infer_cli_module()
    argv = [
        "infer.py",
        "--config",
        "config.toml",
        "--prompt",
        "prompt",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert module.parse_args().preserve_input_audio is False
    monkeypatch.setattr(sys, "argv", [*argv, "--preserve-input-audio"])
    assert module.parse_args().preserve_input_audio is True


def test_infer_cli_passes_effective_preserve_input_audio_to_generate(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    module = _load_infer_cli_module()
    generated_kwargs = {}

    class FakeSession:
        def __init__(self, *, config_value: bool) -> None:
            self.cfg = SimpleNamespace(
                model=SimpleNamespace(
                    type="audio_remux_test",
                    params=SimpleNamespace(
                        inference_routing_telemetry=False,
                        inference_routing_telemetry_layer_stride=1,
                    ),
                ),
                inference=SimpleNamespace(preserve_input_audio=config_value),
            )
            self.pipeline = object()
            self.closed = False

        def generate(self, **kwargs):
            generated_kwargs.update(kwargs)
            return {"status": "ok"}

        def close(self) -> None:
            self.closed = True

    config_session = FakeSession(config_value=True)
    monkeypatch.setattr(
        module.InferenceSession,
        "from_config",
        staticmethod(lambda *args, **kwargs: config_session),
    )
    monkeypatch.setattr(
        module,
        "resolve_family_generation_defaults",
        lambda _model_type: FamilyGenerationDefaults(),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer.py",
            "--config",
            "config.toml",
            "--prompt",
            "prompt",
        ],
    )

    assert module.main() == 0
    assert generated_kwargs["preserve_input_audio"] is True
    capsys.readouterr()

    cli_session = FakeSession(config_value=False)
    generated_kwargs.clear()
    monkeypatch.setattr(
        module.InferenceSession,
        "from_config",
        staticmethod(lambda *args, **kwargs: cli_session),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer.py",
            "--config",
            "config.toml",
            "--prompt",
            "prompt",
            "--preserve-input-audio",
        ],
    )

    assert module.main() == 0
    assert generated_kwargs["preserve_input_audio"] is True
    assert cli_session.cfg.inference.preserve_input_audio is True


def test_ffmpeg_fallback_ignores_audio_text_in_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "generated.mp4"
    source = tmp_path / "source.mp4"
    video.write_bytes(b"generated-video")
    source.write_bytes(b"source-video")
    calls: list[list[str]] = []

    monkeypatch.setattr(
        session_module.shutil,
        "which",
        lambda name: "ffmpeg" if name == "ffmpeg" else None,
    )
    monkeypatch.setitem(sys.modules, "av", None)

    def run(command, *, check=False, capture_output=False, text=False):
        del check, capture_output, text
        argv = [str(part) for part in command]
        calls.append(argv)
        stderr = (
            "Input #0, mov,mp4:\n"
            "  Metadata:\n"
            "    title           : Audio: narration track\n"
            "  Stream #0:0(und): Video: h264\n"
        )
        return _completed(argv, 1, stderr=stderr)

    monkeypatch.setattr(session_module.subprocess, "run", run)
    assert _remux_input_audio(video, source) is False
    assert len(calls) == 1


@pytest.mark.parametrize("out_name", ["clip.pt", "clip.mp4"])
def test_generate_rejects_output_collision_with_source_before_writing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    out_name: str,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"original-source-with-audio")
    latent = tmp_path / "latent.pt"
    torch.save(torch.zeros(1), latent)
    session = _decode_only_session(preserve_input_audio=True)

    def forbid_decode(**kwargs):
        del kwargs
        raise AssertionError("decode_pipeline_media must not overwrite source on path collision")

    monkeypatch.setattr(session_module, "decode_pipeline_media", forbid_decode)
    monkeypatch.setattr(session_module, "runtime_policy_summary", lambda _cfg: {})
    monkeypatch.setattr(
        session_module,
        "get_model_family_provider",
        lambda _model_type: _AudioRemuxProvider(),
    )

    with pytest.raises(ValueError, match="cannot overwrite the source input_video"):
        session.generate(
            prompt="prompt",
            negative_prompt="",
            out_path=tmp_path / out_name,
            input_video=str(source),
            decode_latent=str(latent),
            preserve_input_audio=True,
            frames=2,
            height=8,
            width=8,
            steps=1,
            fps=24.0,
        )

    assert source.read_bytes() == b"original-source-with-audio"


def test_remux_short_audio_preserves_all_generated_video_frames(tmp_path: Path) -> None:
    import shutil

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("ffmpeg/ffprobe unavailable")

    generated = tmp_path / "generated.mp4"
    short_source = tmp_path / "short_audio_source.mp4"
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=8:d=2.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(generated),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=red:s=64x64:r=8:d=0.4",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.4",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            str(short_source),
        ],
        check=True,
    )

    assert _remux_input_audio(generated, short_source) is True

    frames_out = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-select_streams", "v:0",
            "-count_frames",
            "-show_entries", "stream=nb_read_frames",
            "-of", "csv=p=0",
            str(generated),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert int(frames_out) == 16
