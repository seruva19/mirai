"""Provider-owned MaskDiT token masking plans and unreduced masked loss helpers.

This module intentionally stays model-family agnostic (zero imports from
``mirai.core.models.<family>``). Each supporting family provider derives a
:class:`TokenMaskPlan`, synchronously slices its own patch/RoPE/varlen/attention
metadata, scatters kept predictions back to full latent geometry, and normalizes
unreduced flow loss strictly over ``loss_mask.sum()`` before ``flow_loss.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


MASKDIT_MAX_RATIO = 0.75


def resolve_training_progress(step: int, max_steps: int) -> float:
    """Map ``(step, max_steps)`` to a canonical progress scalar in ``[0.0, 1.0]``.

    Boundary rules:
    - ``step <= 0`` maps to ``0.0``.
    - ``max_steps <= 1`` maps ``step >= 1`` to ``1.0`` and ``step <= 0`` to ``0.0``.
    - ``step >= max_steps`` maps to ``1.0``.
    """

    step_i = int(step)
    max_i = int(max_steps)
    if step_i <= 0:
        return 0.0
    if max_i <= 1:
        return 1.0
    if step_i >= max_i:
        return 1.0
    return max(0.0, min(1.0, float(step_i) / float(max_i)))


def validate_maskdit_params(
    *,
    mask_ratio: float,
    unmasked_tail_fraction: float,
) -> tuple[float, float]:
    if isinstance(mask_ratio, bool):
        raise ValueError("training.maskdit_mask_ratio must be a float in [0.0, 0.75].")
    ratio = float(mask_ratio)
    if not math.isfinite(ratio) or ratio < 0.0 or ratio > MASKDIT_MAX_RATIO:
        raise ValueError(
            f"training.maskdit_mask_ratio must be finite and in [0.0, {MASKDIT_MAX_RATIO}]."
        )
    if isinstance(unmasked_tail_fraction, bool):
        raise ValueError(
            "training.maskdit_unmasked_tail_fraction must be a float in [0.0, 1.0]."
        )
    tail = float(unmasked_tail_fraction)
    if not math.isfinite(tail) or tail < 0.0 or tail > 1.0:
        raise ValueError(
            "training.maskdit_unmasked_tail_fraction must be finite and in [0.0, 1.0]."
        )
    return ratio, tail


def effective_maskdit_mask_ratio(
    mask_ratio: float,
    *,
    progress: float | None = None,
    unmasked_tail_fraction: float = 0.15,
) -> float:
    """Return the active mask ratio for the current training progress.

    When ``progress`` enters the final ``unmasked_tail_fraction`` of training
    (``progress >= 1.0 - unmasked_tail_fraction``), masking turns off (`0.0`) so
    the model finishes with full unmasked token layouts.
    """

    ratio, tail = validate_maskdit_params(
        mask_ratio=mask_ratio,
        unmasked_tail_fraction=unmasked_tail_fraction,
    )
    if ratio <= 0.0:
        return 0.0
    if progress is not None and tail > 0.0:
        prog = max(0.0, min(1.0, float(progress)))
        if prog >= 1.0 - tail - 1e-12:
            return 0.0
    return ratio


@dataclass(frozen=True)
class TokenMaskPlan:
    """Per-batch visual token masking plan with explicit visibility vs supervision split.

    Invariants:
    - Protected visual conditioning tokens (e.g., I2V clean prefix frames) are
      always ``True`` in ``visibility_mask`` and never dropped, while remaining
      ``0.0`` in ``loss_mask`` unless explicitly marked supervised.
    - Non-visual conditioning tokens (text, audio, reference images, time tokens)
      recorded in ``conditioning_token_counts`` are always 100% visible and never
      included in visual ``loss_mask``.
    - ``keep_indices`` has shape ``(B, K)`` sorted ascending along dim=-1.
    - ``restore_indices`` has shape ``(B, N)`` where ``restore_indices[b, pos]``
      is the kept slot in ``[0, K)`` if ``pos`` is visible, or ``-1`` if masked.
    """

    batch_size: int
    grid_shape: tuple[int, int, int]
    patch_size: tuple[int, int, int]
    keep_indices: Any  # torch.Tensor[B, K] (int64)
    restore_indices: Any  # torch.Tensor[B, N] (int64)
    visibility_mask: Any  # torch.Tensor[B, N] (bool)
    loss_mask: Any  # torch.Tensor[B, N] (float32)
    protected_token_mask: Any  # torch.Tensor[B, N] (bool)
    supervised_token_mask: Any  # torch.Tensor[B, N] (bool)
    mask_ratio: float
    conditioning_token_counts: tuple[tuple[str, int], ...] = ()

    @property
    def num_visual_tokens(self) -> int:
        gt, gh, gw = self.grid_shape
        return int(gt * gh * gw)

    @property
    def num_kept_tokens(self) -> int:
        return int(self.keep_indices.shape[1])

    @property
    def active(self) -> bool:
        return self.num_kept_tokens < self.num_visual_tokens

    def gather_tokens(self, tokens: Any) -> Any:
        """Gather kept visual tokens ``(B, N, D) -> (B, K, D)``."""

        if torch is None:
            raise RuntimeError("torch is required for TokenMaskPlan.gather_tokens.")
        if tokens.ndim != 3:
            raise ValueError(f"Expected 3D token tensor (B, N, D); got {tuple(tokens.shape)}.")
        idx = self.keep_indices.to(device=tokens.device, dtype=torch.long)
        return torch.gather(
            tokens,
            dim=1,
            index=idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]),
        )

    def scatter_tokens(self, kept_tokens: Any, *, fill_value: float = 0.0) -> Any:
        """Scatter kept visual tokens ``(B, K, D) -> (B, N, D)`` preserving autograd."""

        if torch is None:
            raise RuntimeError("torch is required for TokenMaskPlan.scatter_tokens.")
        if kept_tokens.ndim != 3:
            raise ValueError(
                f"Expected 3D kept token tensor (B, K, D); got {tuple(kept_tokens.shape)}."
            )
        batch_size, kept_len, feat_dim = kept_tokens.shape
        if batch_size != self.batch_size or kept_len != self.num_kept_tokens:
            raise ValueError(
                f"Expected kept tokens of shape ({self.batch_size}, {self.num_kept_tokens}, D); "
                f"got {tuple(kept_tokens.shape)}."
            )
        full = kept_tokens.new_full(
            (self.batch_size, self.num_visual_tokens, feat_dim),
            float(fill_value),
        )
        idx = self.keep_indices.to(device=kept_tokens.device, dtype=torch.long)
        return full.scatter(
            dim=1,
            index=idx.unsqueeze(-1).expand(-1, -1, feat_dim),
            src=kept_tokens,
        )

    def latent_loss_mask(
        self,
        latent_shape: tuple[int, ...],
        *,
        base_loss_mask: Any = None,
        dtype: Any = None,
        device: Any = None,
    ) -> Any:
        """Expand token-level supervised ``loss_mask`` ``(B, N)`` to latent shape ``(B, C, T, H, W)``."""

        if torch is None:
            raise RuntimeError("torch is required for TokenMaskPlan.latent_loss_mask.")
        if len(latent_shape) != 5:
            raise ValueError(f"Expected 5D latent shape (B, C, T, H, W); got {latent_shape}.")
        batch_size, channels, t_dim, h_dim, w_dim = (int(v) for v in latent_shape)
        gt, gh, gw = self.grid_shape
        pt, ph, pw = self.patch_size
        if (batch_size, gt * pt, gh * ph, gw * pw) != (batch_size, t_dim, h_dim, w_dim):
            raise ValueError(
                f"Latent shape {latent_shape} does not match grid {self.grid_shape} x patch {self.patch_size}."
            )
        target_device = device if device is not None else self.loss_mask.device
        target_dtype = dtype if dtype is not None else torch.float32
        patch_mask = self.loss_mask.to(device=target_device, dtype=target_dtype).reshape(
            batch_size, 1, gt, gh, gw
        )
        if pt > 1:
            patch_mask = patch_mask.repeat_interleave(pt, dim=2)
        if ph > 1:
            patch_mask = patch_mask.repeat_interleave(ph, dim=3)
        if pw > 1:
            patch_mask = patch_mask.repeat_interleave(pw, dim=4)
        expanded = patch_mask.expand(batch_size, channels, t_dim, h_dim, w_dim).contiguous()
        if base_loss_mask is not None and isinstance(base_loss_mask, torch.Tensor):
            base = base_loss_mask.to(device=target_device, dtype=target_dtype)
            if base.ndim == 5:
                expanded = expanded * base
            elif base.ndim == 1 and base.shape[0] == batch_size:
                expanded = expanded * base.view(batch_size, 1, 1, 1, 1)
        return expanded

    def compute_masked_per_sample_loss(
        self,
        *,
        prediction: Any,
        target: Any,
        loss_fn: Callable[[Any, Any], Any],
        base_loss_mask: Any = None,
    ) -> Any:
        """Compute unreduced loss normalized strictly by ``loss_mask.sum()`` per sample."""

        if torch is None:
            raise RuntimeError("torch is required for compute_masked_per_sample_loss.")
        raw = loss_fn(prediction, target)
        if not isinstance(raw, torch.Tensor):
            raise TypeError("MaskDiT unreduced loss requires a torch.Tensor loss_fn output.")
        if raw.ndim != 5:
            raise ValueError(
                f"MaskDiT unreduced loss requires 5D per-element tensor (B, C, T, H, W); got {tuple(raw.shape)}."
            )
        mask = self.latent_loss_mask(
            tuple(raw.shape),
            base_loss_mask=base_loss_mask,
            dtype=raw.dtype,
            device=raw.device,
        )
        weighted = raw * mask
        denom = mask.reshape(raw.shape[0], -1).sum(dim=1).clamp(min=1.0)
        return weighted.reshape(raw.shape[0], -1).sum(dim=1) / denom


def derive_patch_masks_from_latent_loss_mask(
    latent_loss_mask: Any,
    *,
    grid_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
) -> tuple[Any, Any]:
    """Derive ``(protected_token_mask, supervised_token_mask)`` from a 5D latent ``loss_mask``.

    A visual patch whose latent loss mask is identically zero (e.g., an I2V
    clean conditioning frame) is treated as a protected conditioning token:
    ``protected_token_mask=True`` (always 100% visible) and
    ``supervised_token_mask=False`` (excluded from supervised loss).
    """

    if torch is None:
        raise RuntimeError("torch is required for derive_patch_masks_from_latent_loss_mask.")
    if not isinstance(latent_loss_mask, torch.Tensor) or latent_loss_mask.ndim != 5:
        raise ValueError("Expected a 5D torch.Tensor latent_loss_mask (B, C, T, H, W).")
    batch_size, channels, t_dim, h_dim, w_dim = latent_loss_mask.shape
    gt, gh, gw = grid_shape
    pt, ph, pw = patch_size
    if (gt * pt, gh * ph, gw * pw) != (t_dim, h_dim, w_dim):
        raise ValueError(
            f"latent_loss_mask shape {tuple(latent_loss_mask.shape)} is incompatible with "
            f"grid {grid_shape} x patch {patch_size}."
        )
    # Reshape to (B, gt, gh, gw, C, pt, ph, pw) and test if any element is supervised (> 0).
    patched = latent_loss_mask.detach().reshape(
        batch_size, channels, gt, pt, gh, ph, gw, pw
    )
    patched = patched.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(batch_size, gt * gh * gw, -1)
    supervised = (patched > 0).any(dim=-1)
    protected = ~supervised
    return protected, supervised


def build_token_mask_plan(
    *,
    batch_size: int,
    grid_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int] = (1, 1, 1),
    mask_ratio: float,
    protected_token_mask: Any = None,
    supervised_token_mask: Any = None,
    conditioning_token_counts: Mapping[str, int] | None = None,
    generator: Any = None,
    device: Any = None,
) -> TokenMaskPlan:
    """Build a deterministic :class:`TokenMaskPlan` for visual tokens.

    - Protected visual tokens are always kept (100% visible) and do not enter
      ``loss_mask`` unless explicitly marked in ``supervised_token_mask``.
    - Non-visual conditioning tokens (recorded in ``conditioning_token_counts``)
      remain 100% visible outside the visual token grid and never enter ``loss_mask``.
    - At least one supervised visual token is always kept per sample (when any
      supervised token exists) so ``loss_mask.sum()`` stays strictly positive.
    """

    if torch is None:
        raise RuntimeError("torch is required for build_token_mask_plan.")
    ratio, _ = validate_maskdit_params(mask_ratio=mask_ratio, unmasked_tail_fraction=0.0)
    b = int(batch_size)
    gt, gh, gw = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    pt, ph, pw = (int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    if b <= 0 or gt <= 0 or gh <= 0 or gw <= 0 or pt <= 0 or ph <= 0 or pw <= 0:
        raise ValueError(
            f"Invalid MaskDiT geometry: batch_size={b}, grid_shape={grid_shape}, patch_size={patch_size}."
        )
    n_tokens = gt * gh * gw
    target_device = torch.device(device) if device is not None else torch.device("cpu")

    if protected_token_mask is None:
        protected = torch.zeros((b, n_tokens), dtype=torch.bool, device=torch.device("cpu"))
    else:
        protected = torch.as_tensor(protected_token_mask, dtype=torch.bool, device=torch.device("cpu"))
        if tuple(protected.shape) != (b, n_tokens):
            raise ValueError(
                f"protected_token_mask must have shape {(b, n_tokens)}; got {tuple(protected.shape)}."
            )

    if supervised_token_mask is None:
        supervised = ~protected
    else:
        supervised = torch.as_tensor(supervised_token_mask, dtype=torch.bool, device=torch.device("cpu"))
        if tuple(supervised.shape) != (b, n_tokens):
            raise ValueError(
                f"supervised_token_mask must have shape {(b, n_tokens)}; got {tuple(supervised.shape)}."
            )

    cond_counts = tuple(
        (str(k), int(v)) for k, v in sorted((conditioning_token_counts or {}).items())
    )

    if ratio <= 0.0:
        arange = torch.arange(n_tokens, dtype=torch.long, device=target_device)
        keep_indices = arange.unsqueeze(0).expand(b, n_tokens).contiguous()
        restore_indices = arange.unsqueeze(0).expand(b, n_tokens).contiguous()
        visibility_mask = torch.ones((b, n_tokens), dtype=torch.bool, device=target_device)
        protected_dev = protected.to(device=target_device)
        supervised_dev = supervised.to(device=target_device)
        loss_mask = supervised_dev.to(dtype=torch.float32)
        return TokenMaskPlan(
            batch_size=b,
            grid_shape=(gt, gh, gw),
            patch_size=(pt, ph, pw),
            keep_indices=keep_indices,
            restore_indices=restore_indices,
            visibility_mask=visibility_mask,
            loss_mask=loss_mask,
            protected_token_mask=protected_dev,
            supervised_token_mask=supervised_dev,
            mask_ratio=0.0,
            conditioning_token_counts=cond_counts,
        )

    # Determine uniform per-sample kept count K across batch so both packed and
    # rectangular batched transformers operate cleanly without extra padding.
    per_sample_protected: list[torch.Tensor] = []
    per_sample_maskable: list[torch.Tensor] = []
    target_k = 0
    for i in range(b):
        prot_idx = torch.nonzero(protected[i], as_tuple=False).reshape(-1)
        mask_idx = torch.nonzero(~protected[i], as_tuple=False).reshape(-1)
        per_sample_protected.append(prot_idx)
        per_sample_maskable.append(mask_idx)
        m = int(mask_idx.numel())
        if m == 0:
            sample_k = int(prot_idx.numel())
        else:
            keep_m = max(1, int(round(m * (1.0 - ratio))))
            keep_m = min(m, keep_m)
            sample_k = int(prot_idx.numel()) + keep_m
        target_k = max(target_k, sample_k)
    target_k = min(n_tokens, max(1, target_k))

    keep_rows: list[torch.Tensor] = []
    restore_rows: list[torch.Tensor] = []
    vis_rows: list[torch.Tensor] = []

    for i in range(b):
        prot_idx = per_sample_protected[i]
        mask_idx = per_sample_maskable[i]
        need_from_maskable = max(0, target_k - int(prot_idx.numel()))
        need_from_maskable = min(int(mask_idx.numel()), need_from_maskable)
        if need_from_maskable > 0:
            # Draw random scores on CPU with the seeded generator for reproducibility.
            scores = torch.rand((int(mask_idx.numel()),), generator=generator, dtype=torch.float32)
            # Ensure at least one supervised maskable token is kept if any exist.
            sup_in_maskable = supervised[i][mask_idx]
            if bool(sup_in_maskable.any()):
                order = torch.argsort(scores)
                chosen_local = order[:need_from_maskable]
                if not bool(sup_in_maskable[chosen_local].any()):
                    sup_positions = torch.nonzero(sup_in_maskable, as_tuple=False).reshape(-1)
                    best_sup = sup_positions[torch.argmin(scores[sup_positions])]
                    chosen_local = chosen_local.clone()
                    chosen_local[-1] = best_sup
                kept_maskable = mask_idx[chosen_local]
            else:
                order = torch.argsort(scores)
                kept_maskable = mask_idx[order[:need_from_maskable]]
            kept = torch.cat((prot_idx, kept_maskable), dim=0)
        else:
            kept = prot_idx
        kept, _ = torch.sort(kept)
        vis = torch.zeros((n_tokens,), dtype=torch.bool)
        vis[kept] = True
        restore = torch.full((n_tokens,), -1, dtype=torch.long)
        restore[kept] = torch.arange(int(kept.numel()), dtype=torch.long)
        keep_rows.append(kept)
        restore_rows.append(restore)
        vis_rows.append(vis)

    keep_indices = torch.stack(keep_rows, dim=0).to(device=target_device)
    restore_indices = torch.stack(restore_rows, dim=0).to(device=target_device)
    visibility_mask = torch.stack(vis_rows, dim=0).to(device=target_device)
    protected_dev = protected.to(device=target_device)
    supervised_dev = supervised.to(device=target_device)
    loss_mask = (visibility_mask & supervised_dev).to(dtype=torch.float32)

    return TokenMaskPlan(
        batch_size=b,
        grid_shape=(gt, gh, gw),
        patch_size=(pt, ph, pw),
        keep_indices=keep_indices,
        restore_indices=restore_indices,
        visibility_mask=visibility_mask,
        loss_mask=loss_mask,
        protected_token_mask=protected_dev,
        supervised_token_mask=supervised_dev,
        mask_ratio=float(ratio),
        conditioning_token_counts=cond_counts,
    )


class VideoMasking:
    """Shared progress, checkpoint RNG and loss handling for patch-grid pipelines."""

    def configure_maskdit(self, *, mask_ratio, unmasked_tail_fraction, seed):
        self._mask_ratio, self._mask_tail = validate_maskdit_params(
            mask_ratio=mask_ratio, unmasked_tail_fraction=unmasked_tail_fraction)
        self._mask_rng = torch.Generator().manual_seed(seed + 7919)

    def set_maskdit_progress(self, progress):
        self._mask_progress = progress

    def get_maskdit_rng_state(self):
        return self._mask_rng.get_state() if hasattr(self, "_mask_rng") else None

    def set_maskdit_rng_state(self, state):
        if state is not None:
            self._mask_rng.set_state(state)

    def video_mask(self, video, patch, mask):
        self._mask_plan = None
        ratio = getattr(self, "_mask_ratio", 0.0)
        if not ratio or not self.transformer.training:
            return None
        ratio = effective_maskdit_mask_ratio(ratio, progress=getattr(self, "_mask_progress", None),
                                              unmasked_tail_fraction=self._mask_tail)
        if not ratio:
            return None
        grid = tuple(n // p for n, p in zip(video.shape[-3:], patch))
        protected = supervised = None
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[:, :video[0].numel()].reshape_as(video)
            elif mask.ndim == 1:
                mask = mask[:, None, None, None, None]
            protected, supervised = derive_patch_masks_from_latent_loss_mask(
                mask.expand_as(video), grid_shape=grid, patch_size=patch)
        self._mask_video_shape = tuple(video.shape)
        self._mask_plan = build_token_mask_plan(
            batch_size=len(video), grid_shape=grid, patch_size=patch, mask_ratio=ratio,
            protected_token_mask=protected, supervised_token_mask=supervised,
            generator=self._mask_rng, device=video.device)
        return self._mask_plan

    def compute_token_masked_per_sample_loss(self, *, prediction, target, inputs, loss_fn):
        plan = getattr(self, "_mask_plan", None)
        if plan is None:
            return None
        raw = loss_fn(prediction, target)
        mask = plan.latent_loss_mask(self._mask_video_shape, dtype=raw.dtype, device=raw.device)
        if raw.ndim == 2:
            mask = torch.nn.functional.pad(mask.flatten(1), (0, raw.shape[1]-mask[0].numel()), value=1)
        if inputs.loss_mask is not None:
            base = inputs.loss_mask
            if base.ndim == 1:
                base = base.reshape(len(base), *([1]*(raw.ndim-1)))
            mask = mask * base
        return (raw * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)
