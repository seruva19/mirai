"""Offline conditioning assets (T5Gemma-9B, Wan2.2 encoder, LightVAE decoder) for Vidu-S3."""

from __future__ import annotations

import gc
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from .vae import LightVAEDecoder, Wan22VideoEncoder


class ViduS3Assets:
    """Manages offline-only text encoder and video codecs for Vidu-S3 Editing-Pro."""

    def __init__(
        self,
        options: Mapping[str, Any],
        *,
        weight_dtype: torch.dtype | None = None,
        text_quantization: str = "none",
    ) -> None:
        self.options = dict(options)
        self.weight_dtype = torch.float32 if weight_dtype is None else weight_dtype
        self.text_weight_dtype = torch.bfloat16 if weight_dtype is None else weight_dtype
        self.text_quantization = str(text_quantization or "none").strip().lower()
        self.max_prompt_length = int(options.get("max_prompt_length", 512))
        self.root = Path(str(options.get("model_path", options.get("path", "")))).expanduser()
        self.text_encoder: Any = None
        self.tokenizer: Any = None
        self.video_encoder: Wan22VideoEncoder | None = None
        self.lightvae_decoder: LightVAEDecoder | None = None

    def _resolve_path(self, key: str, default_rel: str) -> Path:
        raw = self.options.get(key)
        path = Path(str(raw)).expanduser() if raw else (self.root / default_rel)
        if not path.exists():
            raise FileNotFoundError(f"Vidu-S3 asset '{key}' is missing at {path}.")
        return path

    def load_text_encoder(self, device: str | torch.device = "cpu") -> Any:
        if self.text_encoder is None:
            from transformers import AutoConfig, AutoTokenizer
            from transformers.models.t5gemma import T5GemmaEncoderModel

            path = self._resolve_path("text_encoder_path", "text_encoder")
            self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            self.tokenizer.padding_side = "right"
            config = AutoConfig.from_pretrained(str(path), local_files_only=True)
            model_cls: type[Any] = T5GemmaEncoderModel
            if getattr(config, "is_encoder_decoder", False):
                config.is_encoder_decoder = False

                class _PrefixEncoderModel(T5GemmaEncoderModel):
                    base_model_prefix = "model"

                model_cls = _PrefixEncoderModel

            load_kwargs: dict[str, Any] = {
                "config": config,
                "torch_dtype": self.text_weight_dtype,
                "local_files_only": True,
            }
            if self.text_quantization in {"nf4", "int8"}:
                from transformers import BitsAndBytesConfig

                if self.text_quantization == "nf4":
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=self.text_weight_dtype,
                    )
                else:
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            loaded = model_cls.from_pretrained(str(path), **load_kwargs)
            self.text_encoder = loaded.encoder.eval().requires_grad_(False)
        if self.text_quantization not in {"nf4", "int8"}:
            self.text_encoder.to(device)
        return self.text_encoder

    def offload_text_encoder(self) -> None:
        if self.text_encoder is not None:
            if self.text_quantization in {"nf4", "int8"}:
                # BitsAndBytes quantized modules cannot safely round-trip via .to("cpu");
                # release the quantized handle so VRAM returns to the denoiser budget.
                self.text_encoder = None
                gc.collect()
            else:
                self.text_encoder.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def encode_prompt(self, prompt: str, device: str | torch.device = "cpu") -> torch.Tensor:
        model = self.load_text_encoder(device)
        tokens = self.tokenizer(
            [str(prompt)],
            truncation=True,
            max_length=self.max_prompt_length,
            padding=False,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        if input_ids.numel() == 0:
            raise ValueError("Vidu-S3 T5Gemma tokenizer produced zero tokens for the prompt.")
        hidden = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if attention_mask is not None and hidden.shape[0] == 1:
            valid = attention_mask[0].to(dtype=torch.bool)
            if bool(valid.any()):
                hidden = hidden[:, valid]
        expected_dim = int(self.options.get("caption_dim", 3584))
        if int(hidden.shape[-1]) != expected_dim:
            raise ValueError(
                f"Vidu-S3 requires T5Gemma hidden width {expected_dim}, got {hidden.shape[-1]}."
            )
        return hidden

    def load_video_encoder(self, device: str | torch.device = "cpu") -> Wan22VideoEncoder:
        if self.video_encoder is None:
            path = self._resolve_path("video_vae_path", "vae/Wan2.2_VAE.pth")
            self.video_encoder = (
                Wan22VideoEncoder(
                    latent_channels=int(self.options.get("latent_channels", 48)),
                    checkpoint_path=path,
                )
                .eval()
                .requires_grad_(False)
            )
        self.video_encoder.to(device=device, dtype=self.weight_dtype)
        return self.video_encoder

    def load_lightvae_decoder(self, device: str | torch.device = "cpu") -> LightVAEDecoder:
        if self.lightvae_decoder is None:
            path = self._resolve_path("lightvae_path", "lightvae/decoder.safetensors")
            self.lightvae_decoder = (
                LightVAEDecoder(
                    latent_channels=int(self.options.get("latent_channels", 48)),
                    checkpoint_path=path,
                )
                .eval()
                .requires_grad_(False)
            )
        self.lightvae_decoder.to(device=device, dtype=self.weight_dtype)
        return self.lightvae_decoder

    def offload_video_encoder(self) -> None:
        if self.video_encoder is not None:
            self.video_encoder.to("cpu")

    def offload_vae(self) -> None:
        self.offload_video_encoder()
        if self.lightvae_decoder is not None:
            self.lightvae_decoder.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
