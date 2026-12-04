"""Reference-image conditioning from SandAI MAGI-2 Preview (f68a0f9)."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


@dataclass
class Magi2ImageReferences:
    features: torch.Tensor    # [1, M, 48, 1, H, W]
    sizes: torch.Tensor       # [1, M, 2], latent (height, width)
    figure_embeddings: torch.Tensor | None = None

    @property
    def figure_labels(self) -> list[str]:
        return [f"<Figure {i + 1}>" for i in range(self.features.shape[1])]

    def augment_prompt(self, prompt: str) -> str:
        hints = ["The first frame refers to <Figure 1>"]
        try:
            structured = json.loads(prompt)
        except json.JSONDecodeError:
            structured = None
        if isinstance(structured, dict):
            structured["reference_layer"] = hints
            return json.dumps(structured, ensure_ascii=False)
        return f"{prompt}\nreference_layer: {'; '.join(hints)}"


def reference_pixels(image: Image.Image, *, mode: str, long_edge: int) -> torch.Tensor:
    """Fit on a white canvas and align to the released Wan2.2 spatial stride."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if mode == "square":
        width = height = 320
    elif mode == "original":
        longest = max(image.size)
        width = max(1, image.width * long_edge // longest)
        height = max(1, image.height * long_edge // longest)
    else:
        raise ValueError(f"Unknown MAGI-2 reference resize mode: {mode!r}.")
    scale = min(width / image.width, height / image.height)
    fitted = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    aligned = (max(16, width // 16 * 16), max(16, height // 16 * 16))
    pixels = np.array(canvas.resize(aligned, Image.Resampling.LANCZOS), copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1)[None, :, None].float().div_(127.5).sub_(1)


@torch.inference_mode()
def encode_image_references(
    images: list[object], *, vae_path: Path, mode: str, long_edge: int, device: str,
) -> Magi2ImageReferences:
    from mirai.vendors.magi2_preview.model.vae2_2 import get_vae2_2

    if not images:
        raise ValueError("MAGI-2 image conditioning requires at least one reference image.")
    frames = []
    for image in images:
        if isinstance(image, Image.Image):
            frames.append(reference_pixels(image, mode=mode, long_edge=long_edge))
        elif isinstance(image, (str, Path)):
            with Image.open(Path(image).expanduser()) as opened:
                frames.append(reference_pixels(opened, mode=mode, long_edge=long_edge))
        else:
            raise TypeError("MAGI-2 image conditioning requires an image path or PIL image.")
    if not vae_path.is_file():
        raise FileNotFoundError(f"MAGI-2 reference image encoder is missing at {vae_path}.")
    # Torch 2.8 Dynamo can fail to guard the causal encoder's mutable frame cache.
    vae = get_vae2_2(str(vae_path), device=device, weight_dtype=torch.float32, eager=True)
    try:
        latents = [vae.encode(frame.to(device))[0] for frame in frames]
    finally:
        del vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sizes = torch.tensor([[latent.shape[-2:] for latent in latents]], dtype=torch.long)
    if any(latent.shape[:2] != (48, 1) for latent in latents):
        raise ValueError("MAGI-2 image encoder must return [48, 1, H, W] per image.")
    return Magi2ImageReferences(torch.stack(latents).unsqueeze(0), sizes.to(device))
