"""Coarse-to-fine hybrid relay policy switching draft -> corrector at sigma_switch."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import torch


@dataclass(frozen=True)
class RelayCompatibilityFingerprint:
    """Compatibility contract checked before switching draft -> corrector providers."""

    vae_signature: str
    latent_channels: int
    t_convention: str
    flow_shift: float


class RelayProvider(Protocol):
    """Typed provider boundary for hybrid relay without family-name branching."""

    def compatibility_fingerprint(self) -> RelayCompatibilityFingerprint: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def step(self, latents: torch.Tensor, sigma: float, context: Any) -> torch.Tensor: ...


def validate_relay_compatibility(
    draft: RelayCompatibilityFingerprint,
    corrector: RelayCompatibilityFingerprint,
) -> None:
    """Fail closed when draft and corrector providers disagree on latent/solver contracts."""
    if draft.vae_signature != corrector.vae_signature:
        raise ValueError(
            f"Hybrid relay VAE signature mismatch: {draft.vae_signature!r} vs {corrector.vae_signature!r}."
        )
    if draft.latent_channels != corrector.latent_channels:
        raise ValueError(
            f"Hybrid relay latent_channels mismatch: {draft.latent_channels} vs {corrector.latent_channels}."
        )
    if draft.t_convention != corrector.t_convention:
        raise ValueError(
            f"Hybrid relay t_convention mismatch: {draft.t_convention!r} vs {corrector.t_convention!r}."
        )
    if not math.isclose(float(draft.flow_shift), float(corrector.flow_shift), rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"Hybrid relay flow_shift mismatch: {draft.flow_shift} vs {corrector.flow_shift}."
        )


class HybridRelayPolicy:
    """Run high-sigma steps on a draft provider and low-sigma steps on the corrector."""

    def __init__(self, *, sigma_switch: float) -> None:
        if (
            not isinstance(sigma_switch, (int, float))
            or not math.isfinite(float(sigma_switch))
            or not 0.0 < float(sigma_switch) < 1.0
        ):
            raise ValueError("hybrid_relay_sigma_switch must be finite and strictly in (0, 1).")
        self.sigma_switch = float(sigma_switch)

    def run(
        self,
        latents: torch.Tensor,
        sigmas: Sequence[float],
        draft: RelayProvider,
        corrector: RelayProvider,
        context: Any = None,
    ) -> tuple[torch.Tensor, dict[str, int | bool]]:
        """Execute draft -> corrector relay with guaranteed draft unload before corrector load."""
        validate_relay_compatibility(
            draft.compatibility_fingerprint(),
            corrector.compatibility_fingerprint(),
        )
        sigma_values: list[float] = []
        for s in sigmas:
            sf = float(s)
            if not math.isfinite(sf):
                raise ValueError(f"Hybrid relay received non-finite sigma value: {s!r}.")
            if sigma_values and sf > sigma_values[-1]:
                raise ValueError(
                    f"Hybrid relay requires a monotonically non-increasing sigma schedule "
                    f"(got {sf} after {sigma_values[-1]})."
                )
            sigma_values.append(sf)
        x = latents.clone()
        draft_steps = 0
        corrector_steps = 0
        draft_unloaded = False
        high_sigmas = [s for s in sigma_values if s >= self.sigma_switch]
        low_sigmas = [s for s in sigma_values if s < self.sigma_switch]

        try:
            if high_sigmas:
                draft.load()
                try:
                    for sigma in high_sigmas:
                        x = draft.step(x, sigma, context)
                        draft_steps += 1
                finally:
                    draft.unload()
                    draft_unloaded = True
            else:
                draft_unloaded = True

            if low_sigmas:
                corrector.load()
                try:
                    for sigma in low_sigmas:
                        x = corrector.step(x, sigma, context)
                        corrector_steps += 1
                finally:
                    corrector.unload()
        except Exception:
            if not draft_unloaded:
                draft.unload()
            raise

        return x, {
            "draft_steps": draft_steps,
            "corrector_steps": corrector_steps,
            "draft_unloaded_before_corrector": draft_unloaded,
        }
