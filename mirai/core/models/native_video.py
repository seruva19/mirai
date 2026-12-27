"""Native video pipeline contracts for sparse-MoE diffusion models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mirai.core.models.base import BasePipeline

if TYPE_CHECKING:
    from mirai.core.inference.conditioning import (
        InferenceConditioningRequest,
        PreparedInferenceConditioning,
    )

# Frame rate written when neither the caller nor the model family states one.
DEFAULT_OUTPUT_FPS = 8.0
JOINT_MEDIA_LATENTS_FORMAT = "mirai.joint_media_latents"
JOINT_MEDIA_LATENTS_VERSION = 2


@dataclass(frozen=True)
class JointMediaLatents:
    """Typed denoiser output for models that jointly generate video and audio."""

    video: Any
    audio: Any
    audio_lengths: Any | None = None
    fps: float | None = None
    sample_rate: int | None = None
    requested_frame_count: int | None = None

    def validate(self) -> "JointMediaLatents":
        import torch

        if not isinstance(self.video, torch.Tensor) or not isinstance(self.audio, torch.Tensor):
            raise TypeError("Joint media video and audio latents must be tensors.")
        if self.audio_lengths is not None and not isinstance(self.audio_lengths, torch.Tensor):
            raise TypeError("Joint media audio_lengths must be a tensor when provided.")
        if self.fps is not None and float(self.fps) <= 0:
            raise ValueError("Joint media fps must be positive when provided.")
        if self.sample_rate is not None and int(self.sample_rate) <= 0:
            raise ValueError("Joint media sample_rate must be positive when provided.")
        if self.requested_frame_count is not None and (
            isinstance(self.requested_frame_count, bool)
            or not isinstance(self.requested_frame_count, int)
            or self.requested_frame_count <= 0
        ):
            raise ValueError("Joint media requested_frame_count must be a positive integer when provided.")
        return self

    def detach_cpu(self) -> "JointMediaLatents":
        self.validate()
        return JointMediaLatents(
            video=self.video.detach().cpu(),
            audio=self.audio.detach().cpu(),
            audio_lengths=(
                self.audio_lengths.detach().cpu() if self.audio_lengths is not None else None
            ),
            fps=self.fps,
            sample_rate=self.sample_rate,
            requested_frame_count=self.requested_frame_count,
        )

    def to_payload(self) -> dict[str, Any]:
        value = self.detach_cpu()
        return {
            "format": JOINT_MEDIA_LATENTS_FORMAT,
            "version": JOINT_MEDIA_LATENTS_VERSION,
            "video": value.video,
            "audio": value.audio,
            "audio_lengths": value.audio_lengths,
            "fps": value.fps,
            "sample_rate": value.sample_rate,
            "requested_frame_count": value.requested_frame_count,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> "JointMediaLatents":
        if not isinstance(payload, dict):
            raise TypeError("Joint media latent payload must be a dictionary.")
        expected = {
            "format", "version", "video", "audio", "audio_lengths", "fps", "sample_rate"
        }
        if not expected.issubset(payload):
            raise ValueError("Joint media latent payload fields are incomplete.")
        if payload["format"] != JOINT_MEDIA_LATENTS_FORMAT:
            raise ValueError("Unknown joint media latent payload format.")
        if payload["version"] not in (1, JOINT_MEDIA_LATENTS_VERSION):
            raise ValueError(f"Unsupported joint media latent version: {payload['version']!r}.")
        if payload["version"] == JOINT_MEDIA_LATENTS_VERSION:
            expected.add("requested_frame_count")
        if set(payload) != expected:
            raise ValueError(f"Joint media latent payload fields do not match version {payload['version']}.")
        return cls(
            video=payload["video"],
            audio=payload["audio"],
            audio_lengths=payload["audio_lengths"],
            fps=payload["fps"],
            sample_rate=payload["sample_rate"],
            requested_frame_count=payload.get("requested_frame_count"),
        ).validate()


@dataclass(frozen=True)
class DecodedMedia:
    """Family-decoded RGB frames with optional waveform audio."""

    frames: Any
    audio: Any | None = None
    sample_rate: int | None = None


def _ceil_div(value: int, divisor: int) -> int:
    return max(1, (max(1, int(value)) + max(1, int(divisor)) - 1) // max(1, int(divisor)))


@dataclass(frozen=True)
class VideoLatentLayout:
    """Model-owned mapping from requested pixels/frames to latent geometry."""

    latent_channels: int
    temporal_downsample: int = 1
    spatial_downsample: int = 8
    layout: str = "BCTHW"
    frame_count_modulus: int | None = None
    frame_count_remainder: int = 0
    frame_count_rule: str = ""
    request_spatial_multiple: int | None = None
    # Playback rate of the frames the model's decoder physically emits. It is
    # not derivable from the request: a decoder that emits fewer frames than the
    # requested timeline spans covers the same duration only at a lower rate.
    # ``None`` means the family declares no rate and the caller's default stands.
    native_output_fps: float | None = None

    def validate_request(self, *, frame_count: int, height: int, width: int) -> None:
        frame_count = int(frame_count)
        height = int(height)
        width = int(width)
        if frame_count <= 0:
            raise ValueError("frame_count must be > 0.")
        if height <= 0:
            raise ValueError("height must be > 0.")
        if width <= 0:
            raise ValueError("width must be > 0.")
        if str(self.layout).upper() != "BCTHW":
            raise ValueError(f"Unsupported video latent layout '{self.layout}'.")

        modulus_value = self.frame_count_modulus
        if modulus_value is not None:
            modulus = int(modulus_value)
            if modulus <= 0:
                raise ValueError("frame_count_modulus must be > 0 when set.")
            expected = int(self.frame_count_remainder) % modulus
            if frame_count % modulus != expected:
                rule = str(self.frame_count_rule).strip() or (
                    f"{expected} modulo {modulus}"
                )
                raise ValueError(
                    f"frame_count={frame_count} is unsupported for this video "
                    f"latent layout; expected {rule}."
                )

        multiple_value = self.request_spatial_multiple
        if multiple_value is not None:
            multiple = int(multiple_value)
            if multiple <= 0:
                raise ValueError("request_spatial_multiple must be > 0 when set.")
            if height % multiple != 0 or width % multiple != 0:
                raise ValueError(
                    f"height={height} and width={width} are unsupported for this "
                    f"video latent layout; both must be multiples of {multiple}."
                )

    def preview_geometry(
        self,
        *,
        frame_count: int,
        height: int,
        width: int,
    ) -> tuple[int, int, int, int]:
        self.validate_request(frame_count=frame_count, height=height, width=width)
        return (
            max(1, int(self.latent_channels)),
            _ceil_div(frame_count, self.temporal_downsample),
            _ceil_div(height, self.spatial_downsample),
            _ceil_div(width, self.spatial_downsample),
        )


class NativeVideoPipeline(BasePipeline):
    """Base contract for native sparse-MoE video diffusion backends."""

    supports_sparse_cache_coupling = False
    native_block_sparse_cfg_modes: tuple[str, ...] = ()

    def configure_token_merge(self, ratio: float) -> None:
        from .spatiotemporal_token_merge import TokenMergePolicy

        self._token_merge_policy = TokenMergePolicy(ratio)
        if self.transformer is not None:
            self.transformer._mirai_token_merge = self._token_merge_policy

    def prepare_inference_runtime(self) -> None:
        """Prepare family-owned inference math after loading weights/adapters."""

    def release_inference_runtime(self) -> None:
        """Release family-owned inference resources at session close."""

    def validate_inference_compile(self, *, enabled: bool) -> None:
        """Reject incompatible family-owned inference policies before compilation."""

    def configure_flashinfer_dit_ops(self) -> None:
        raise ValueError(f"{type(self).__name__} does not support FlashInfer DiT operations.")

    def configure_sparse_attention(self, policy: Any) -> None:
        raise ValueError(f"{type(self).__name__} does not support sparse attention.")

    def configure_lazy_sparse_backward(self, policy: Any) -> None:
        raise ValueError(f"{type(self).__name__} does not support lazy sparse attention backward.")

    def sparse_cache_coupling(self, controller: Any) -> Any:
        raise ValueError(f"{type(self).__name__} does not support sparse-cache coupling.")

    def get_video_latent_layout(self) -> VideoLatentLayout:
        raise NotImplementedError(
            f"{type(self).__name__} must declare its video latent layout."
        )

    def preview_latent_geometry(
        self, *, frame_count: int, height: int, width: int
    ) -> tuple[int, int, int, int]:
        return self.get_video_latent_layout().preview_geometry(
            frame_count=frame_count,
            height=height,
            width=width,
        )

    def i2v_conditioning_frame_dim(self, *, latents: Any) -> int:
        if int(getattr(latents, "ndim", 0)) == 5:
            layout = str(self.get_video_latent_layout().layout).upper()
            if layout == "BCTHW":
                return 2
            raise ValueError(f"Unsupported video latent layout '{layout}'.")
        return super().i2v_conditioning_frame_dim(latents=latents)

    def load_text_encoder(self, *, device: str) -> None:
        _ = device
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native text encoder loading."
        )

    def set_text_encoder_weight_quantization(self, mode: str) -> None:
        key = str(mode).strip().lower()
        if key != "none":
            raise ValueError(
                f"{type(self).__name__} does not implement text-encoder "
                f"weight quantization '{mode}'."
            )

    def encode_prompt(self, prompt: str, *, device: str) -> Any:
        _ = prompt, device
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native prompt encoding."
        )

    def prepare_inference_conditioning(
        self,
        request: "InferenceConditioningRequest",
        *,
        device: str,
        generator: Any,
    ) -> "PreparedInferenceConditioning":
        """Prepare optional media conditioning through a family-owned hook."""
        _ = device, generator
        from mirai.core.inference.conditioning import (
            IMAGE_TO_VIDEO,
            VIDEO_TO_VIDEO,
            PreparedInferenceConditioning,
        )

        request.validate()
        if request.task in {IMAGE_TO_VIDEO, VIDEO_TO_VIDEO}:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement {request.task} conditioning."
            )
        return PreparedInferenceConditioning.unconditioned(request)

    def encode_conditioned_prompt(
        self,
        prompt: str,
        *,
        prepared: "PreparedInferenceConditioning",
        device: str,
    ) -> Any:
        """Encode text plus provider-prepared prompt media when supported."""
        if prepared.prompt_media is not None:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement multimodal prompt encoding."
            )
        return self.encode_prompt(prompt, device=device)

    def offload_text_encoder(self) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native text encoder offload."
        )

    def encode_conditioned_prompt_pair(
        self, prompt: str, negative_prompt: str, *,
        prepared: "PreparedInferenceConditioning", device: str,
    ) -> tuple[Any, Any]:
        """Encode both CFG branches and allow a provider to bind shared references."""
        return (
            self.encode_conditioned_prompt(prompt, prepared=prepared, device=device),
            self.encode_conditioned_prompt(negative_prompt, prepared=prepared, device=device),
        )

    def release_base_transformer(self) -> None:
        """Release denoiser device residency before another large component runs."""
        model = self.get_training_model()
        if model is not None:
            model.to(device="cpu")
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ModuleNotFoundError:  # pragma: no cover
            pass

    def load_vae(self, *, device: str) -> None:
        _ = device
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native VAE loading."
        )

    def decode_latents_native(self, latents: list[Any]) -> Any:
        _ = latents
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native VAE decoding."
        )

    def decode_media_native(self, latents: Any) -> DecodedMedia:
        """Decode a video-only result; joint families override this hook."""
        video = latents.video if isinstance(latents, JointMediaLatents) else latents
        return DecodedMedia(frames=self.decode_latents_native([video]))

    def offload_vae(self) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement native VAE offload."
        )


def resolve_output_fps(*, pipeline: Any, requested: float | None) -> float:
    """Resolve the rate a decoded clip is written at.

    An explicit request always wins. Otherwise a native family that declares
    ``native_output_fps`` on its latent layout supplies it, so a decoder that
    emits fewer physical frames than the requested timeline covers still plays
    back over the requested duration instead of at a generic default.
    """
    if requested is not None:
        return float(requested)
    if isinstance(pipeline, NativeVideoPipeline):
        declared = pipeline.get_video_latent_layout().native_output_fps
        if declared is not None:
            return float(declared)
    return DEFAULT_OUTPUT_FPS
