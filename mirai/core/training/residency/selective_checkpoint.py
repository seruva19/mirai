"""Operator-selective activation checkpoint policy."""

from __future__ import annotations

from functools import partial


_SAVE_OP_NAMES = frozenset(
    {
        "aten.mm.default",
        "aten.bmm.default",
        "aten.addmm.default",
        "aten._scaled_dot_product_flash_attention.default",
        "aten._scaled_dot_product_efficient_attention.default",
    }
)


def make_selective_checkpoint_context_fn():
    """Cache expensive matrix/attention ops and recompute elementwise work."""
    try:
        from torch.utils.checkpoint import (
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )
    except ImportError as exc:  # pragma: no cover - torch-version guard
        raise RuntimeError(
            "gradient_checkpointing='selective' requires "
            "torch.utils.checkpoint.create_selective_checkpoint_contexts."
        ) from exc

    def policy_fn(ctx, op, *args, **kwargs):
        _ = ctx, args, kwargs
        name = str(op)
        if name in _SAVE_OP_NAMES:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return partial(create_selective_checkpoint_contexts, policy_fn)


def make_tape_sac_policy(budget_gib: float, *, recompute_moe_act: bool = False, dependency_search: bool = False,
                         reload_cost_ms_per_gb: float = 0.0, layer_profile_path: str = "", architecture: str | None = None):
    """Construct the eager tape policy only when it is explicitly enabled."""
    from mirai.core.training.residency.tape_sac import make_tape_sac_controller

    return make_tape_sac_controller(
        budget_gib,
        recompute_moe_act=recompute_moe_act,
        dependency_search=dependency_search,
        reload_cost_ms_per_gb=reload_cost_ms_per_gb, layer_profile_path=layer_profile_path, architecture=architecture,
    )


def checkpoint_moe(module, *args, **kwargs):
    """Replay only the FFN, including router randomness and dispatch context."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if not torch.is_grad_enabled() or not module.training:
        return module(*args, **kwargs)
    return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
