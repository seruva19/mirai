"""Offline Editing-Pro pairs using the inference conditioning assets."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from mirai.core.dataset.bucketing.bucket_resolve import (
    bucket_id, choose_frame_bucket, choose_resolution_bucket,
)
from mirai.core.dataset.cache import EncodedMediaVariant
from mirai.core.dataset.fingerprint import media_fingerprint
from mirai.core.dataset.media.media_resize import resize_crop_tensor
from mirai.core.dataset.native_encode import (
    BucketInfo, NativeCacheStatus, _load_image_media, _load_video_media,
)
from mirai.core.models.providers import NativeCacheEncoderConfig

from .assets import ViduS3Assets
from .vae import VIDU_S3_SPATIAL_STRIDE, pad_video_frames_4k_plus_1


class ViduS3NativeCacheEncoder:
    latent_channels = 48

    def __init__(self, config: NativeCacheEncoderConfig):
        if not config.enabled:
            raise ValueError("Vidu-S3 caching requires allow_distilled_training = true")
        self.config = config
        options = dict(config.family_params, model_path=config.model_path)
        if config.text_encoder_path:
            options.setdefault("text_encoder_path", config.text_encoder_path)
        quant = options.get("text_encoder_weight_quantization", config.text_encoder_weight_quantization)
        dtype = {
            "fp32": torch.float32, "float32": torch.float32,
            "fp16": torch.float16, "float16": torch.float16,
        }.get(config.dtype_name, torch.bfloat16)
        self.assets = ViduS3Assets(options, weight_dtype=dtype, text_quantization=quant)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._text: tuple[Path, torch.Tensor] | None = None

    def status(self) -> NativeCacheStatus:
        return NativeCacheStatus(
            self.config.enabled, self.assets.video_encoder is not None,
            self.assets.text_encoder is not None, False, "wan22",
            f"t5gemma-{self.assets.text_quantization}", "none",
        )

    def encode_clip(self, media_path: Path) -> None:
        return None

    def encode_text(self, caption: str) -> torch.Tensor:
        try:
            return self.assets.encode_prompt(caption, device=self.device)[0].detach().cpu()
        finally:
            self.assets.offload_text_encoder()

    def encode_text_for_media(self, caption: str, media_path: Path) -> torch.Tensor:
        if self._text is not None and self._text[0] == media_path:
            return self._text[1]
        return self.encode_text(caption)

    def encode_latent(self, media_path: Path) -> tuple[torch.Tensor, BucketInfo | None]:
        result = self.encode_media_variant(media_path, clip_index=0, clip_count=1)
        return result.latent, result.bucket

    def _precomputed(self, path: Path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(data, torch.Tensor):
            data = {"latent": data}
        if not isinstance(data, dict):
            raise ValueError("Expected a Vidu-S3 tensor or precomputed sample")
        target = data.get("target_latents", data.get("latents", data.get("latent")))
        extras = data.get("extra_tensors", data)
        source = extras.get("source_latents", target)
        refs = extras.get("reference_latents", ())
        if refs is None:
            refs = ()
        if isinstance(refs, torch.Tensor) and refs.ndim == 6 and len(refs) == 1:
            refs = refs[0]
        if "reference_counts" in extras:
            count = int(extras["reference_counts"])
            if not 0 <= count <= len(refs):
                raise ValueError("Invalid cached reference_counts")
            refs = refs[:count]
        text = data.get("text_embeds", data.get("text_embed"))
        if isinstance(text, dict):
            text = text.get("caption", text.get("t5"))
        if text is not None:
            if text.ndim == 3 and len(text) == 1:
                text = text[0]
            if text.ndim != 2 or not text.numel() or not text.isfinite().all():
                raise ValueError("Expected finite precomputed text embeddings [S, D]")
            self._text = (path, text)
        return self._variant(target, source, refs, None, {})

    def _variant(self, target, source, refs, bucket, metadata):
        def latent(value):
            if isinstance(value, torch.Tensor) and value.ndim == 5 and len(value) == 1:
                value = value[0]
            if (not isinstance(value, torch.Tensor) or value.ndim != 4 or not value.numel()
                    or value.shape[0] != self.latent_channels or not value.is_floating_point()):
                raise ValueError("Expected a Vidu-S3 [C, T, H, W] latent")
            return value.detach().cpu()

        target, source = latent(target), latent(source)
        if source.shape != target.shape or len(refs) > 2:
            raise ValueError("Expected aligned editing latents and at most two references")
        # Cache fields must be nonempty and stackable even in mixed 0/1/2-reference batches.
        padded = target.new_zeros(2, self.latent_channels, 1, *target.shape[-2:])
        for i, ref in enumerate(refs):
            ref = latent(ref)
            if ref.shape != padded[i].shape:
                raise ValueError("Cached reference images must match the target grid and have T=1")
            padded[i] = ref
        extras = {
            "source_latents": source, "reference_latents": padded,
            "reference_counts": torch.tensor(len(refs), dtype=torch.long),
        }
        return EncodedMediaVariant(
            target, bucket, extras, {name: {"collation": "stack"} for name in extras}, metadata,
        )

    def _pixels(self, path: Path):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            return _load_image_media(path)
        return _load_video_media(path, max_frames=self.config.max_frames)

    def encode_media_variant(self, media_path: Path, *, clip_index: int, clip_count: int) -> EncodedMediaVariant:
        if clip_count != 1 or clip_index != 0:
            raise ValueError("Vidu-S3 caching requires clips_per_video = 1")
        self._text = None
        sidecar = media_path.with_suffix(".json")
        data = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object for Vidu-S3 editing metadata")
        source_name = data.get("source_video")
        names = data.get("reference_images", [])
        if not isinstance(names, list) or len(names) > 2:
            raise ValueError("Expected an ordered list of 0..2 reference_images")
        if media_path.suffix.lower() == ".pt":
            if source_name is not None or names:
                raise ValueError("Include precomputed source and reference latents in the .pt sample")
            return self._precomputed(media_path)

        def resolve(name):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Editing media paths must be nonempty strings")
            path = media_path.parent / name
            if not path.is_file():
                raise FileNotFoundError(path)
            return path

        source_path = resolve(source_name) if source_name is not None else None
        images = [resolve(name) for name in names]
        metadata = {"editing_inputs": [
            media_fingerprint(path, strict=True) for path in [source_path, *images] if path is not None
        ]}
        pixels = self._pixels(media_path)
        frames, h, w = pixels.shape[1:]
        cfg = self.config
        if cfg.enable_bucketing:
            if cfg.resolution_buckets:
                h, w = choose_resolution_bucket(h, w, cfg.resolution_buckets)
            frames = choose_frame_bucket(frames, cfg.frame_buckets or [cfg.max_frames])
        stride = VIDU_S3_SPATIAL_STRIDE
        h, w = (max(stride, n // stride * stride) for n in (h, w))

        def resize(value):
            return resize_crop_tensor(value, h, w, mode=cfg.bucket_resize_mode).unsqueeze(0) / 127.5 - 1

        def video(value):
            aligned, _ = pad_video_frames_4k_plus_1(resize(value[:, :frames]), min_frames=frames)
            return encoder.encode_video(aligned, pad_to_min_frames=False)[0][0].cpu()

        try:
            encoder = self.assets.load_video_encoder(device=self.device)
            target = video(pixels)
            source = target
            if source_path is not None:
                raw = self._pixels(source_path)
                if min(frames, raw.shape[1]) != min(frames, pixels.shape[1]):
                    raise ValueError("source_video and target must have aligned frame counts")
                source = video(raw)
            refs = [encoder.encode_reference_image(resize(_load_image_media(path)))[0].cpu()
                    for path in images]
        finally:
            self.assets.offload_video_encoder()
        frames = 1 + (target.shape[1] - 1) * encoder.temporal_stride
        bucket = BucketInfo(bucket_id(h, w, frames), h, w, frames) if cfg.enable_bucketing else None
        return self._variant(target, source, refs, bucket, metadata)
