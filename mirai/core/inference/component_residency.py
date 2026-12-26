"""Inference-session component-residency option resolution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceComponentResidency:
    text_encoder: bool = False
    vae: bool = False

    def validate(self, *, stage_text_encoder: bool, stage_vae: bool) -> None:
        if stage_text_encoder and self.text_encoder:
            raise ValueError("inference.stage_text_encoder_before_denoiser=true is incompatible "
                             "with inference.keep_text_encoder_resident=true.")
        if stage_vae and self.vae:
            raise ValueError("inference.stage_vae_after_denoiser=true is incompatible "
                             "with inference.keep_vae_resident=true.")


def resolve_inference_component_residency(
    *,
    config_text_encoder: bool,
    config_vae: bool,
    text_encoder_override: bool | None,
    vae_override: bool | None,
) -> InferenceComponentResidency:
    """Resolve CLI/API overrides without weakening default-off config behavior."""
    return InferenceComponentResidency(
        text_encoder=(
            bool(config_text_encoder)
            if text_encoder_override is None
            else bool(text_encoder_override)
        ),
        vae=bool(config_vae) if vae_override is None else bool(vae_override),
    )


def residency_overrides(
    keep_text_encoder_resident: bool | None, keep_vae_resident: bool | None,
) -> dict[str, bool]:
    return {key: value for key, value in (
        ("keep_text_encoder_resident", keep_text_encoder_resident),
        ("keep_vae_resident", keep_vae_resident),
    ) if value is not None}
