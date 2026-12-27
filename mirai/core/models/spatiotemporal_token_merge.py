"""Static video patch pairing and per-forward discrete routing state."""

from dataclasses import dataclass
from itertools import islice

import torch


@dataclass(frozen=True)
class TokenMergeFamilySpec:
    video_mask: torch.Tensor
    sample_ids: torch.Tensor
    coordinates: torch.Tensor


@dataclass(frozen=True)
class TokenMergeContext:
    kept: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    inverse: torch.Tensor

    def merge(self, x):
        if len(x) != len(self.inverse):
            raise ValueError("Token layout does not match the input")
        if not len(self.left):
            return x
        result = x.index_select(0, self.kept)
        pairs = torch.lerp(x.index_select(0, self.left), x.index_select(0, self.right), 0.5)
        return result.index_copy_(0, self.inverse[self.left], pairs)


def _plan(spec: TokenMergeFamilySpec, ratio: float, device, *, uniform=False) -> TokenMergeContext:
    n = len(spec.video_mask)
    if (
        spec.video_mask.shape != (n,)
        or spec.video_mask.dtype != torch.bool
        or spec.sample_ids.shape != (n,)
        or spec.coordinates.shape != (n, 3)
    ):
        raise ValueError("Expected a video mask, sample IDs and three coordinates per token")
    samples = {}
    if ratio:
        for i, (eligible, sample, coord) in enumerate(
            zip(
                spec.video_mask.tolist(),
                spec.sample_ids.tolist(),
                spec.coordinates.tolist(),
                strict=True,
            )
        ):
            if eligible:
                samples.setdefault(sample, {}).setdefault(tuple(coord), i)
    pairs = []
    for grid in samples.values():
        group = []
        pairs.append(group)
        remaining = int(len(grid) * ratio)
        used = set()
        for (t, h, w), i in sorted(grid.items()):
            if not remaining:
                break
            if i in used:
                continue
            for neighbor in ((t, h, w + 1), (t, h + 1, w), (t + 1, h, w)):
                j = grid.get(neighbor)
                if j is not None and j not in used:
                    group.append((j, i))
                    used.update((i, j))
                    remaining -= 1
                    break
    # Dense batches must retain the same number of rows per sample.
    limit = min(map(len, pairs), default=0) if uniform else None
    destinations = dict(pair for group in pairs for pair in islice(group, limit))
    kept = [i for i in range(n) if i not in destinations]
    positions = {i: k for k, i in enumerate(kept)}
    inverse = [positions[destinations.get(i, i)] for i in range(n)]

    def indices(values):
        return torch.tensor(list(values), device=device, dtype=torch.long)

    return TokenMergeContext(
        indices(kept), indices(destinations.values()), indices(destinations), indices(inverse)
    )


def merge_spatiotemporal_tokens(x, spec: TokenMergeFamilySpec, *, mode: str, ratio: float):
    if (
        type(ratio) not in (int, float)
        or not 0 <= ratio <= 0.5
        or mode != ("static_patches" if ratio else "off")
    ):
        raise ValueError("Invalid spatiotemporal token merge mode or ratio")
    context = _plan(spec, ratio, x.device)
    return context.merge(x), context


class _Unmerge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, inverse, out):
        ctx.mark_dirty(out)
        ctx.save_for_backward(inverse)
        ctx.count = len(x)
        torch.index_select(x, 0, inverse, out=out)
        return out

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.new_zeros((ctx.count, *grad.shape[1:])).index_add_(0, inverse, grad), None, None


def unmerge_spatiotemporal_tokens(x, context: TokenMergeContext, *, out):
    if (
        out.requires_grad
        or out._base is not None
        or not out.is_contiguous()
        or out.storage_offset() != 0
        # A Python storage wrapper can itself increase the storage use count.
        # Saved tensors can share TensorImpl, detached aliases share only storage.
        or out._use_count() != 1
        or torch._C._storage_Use_Count(torch._C._storage_address(out)) != 1
        or out.shape != (len(context.inverse), *x.shape[1:])
        or len(x) != len(context.kept)
        or out.dtype != x.dtype
        or out.device != x.device
        or (out.numel() and torch._C._storage_address(out) == torch._C._storage_address(x))
    ):
        raise ValueError(
            "Unmerge requires an independent output buffer matching the original layout"
        )
    return _Unmerge.apply(x, context.inverse, out)


class RoutingReplayBuffer:
    """One buffer per forward, retained by that microbatch's checkpoint closures."""

    def __init__(self):
        self._ids = {}

    def record(self, layer, batch, ids):
        self._ids[layer, batch] = ids.detach().clone()

    def replay(self, layer, batch, logits):
        ids = self._ids[layer, batch].to(logits.device)
        return ids, logits.softmax(-1).gather(-1, ids)

    def checkpoint_route(self, layer, ids=None):
        if ids is None:
            return self._ids.get((layer, 0))
        self.record(layer, 0, ids)

    def select(self, layer, ids):
        if (layer, 0) not in self._ids:
            self.record(layer, 0, ids)
            return ids
        saved = self._ids[layer, 0]
        if saved.shape != ids.shape:
            raise RuntimeError("Checkpoint route shape changed")
        return saved


@dataclass
class TokenMergePlan:
    context: TokenMergeContext
    routes: RoutingReplayBuffer

    def merge(self, x):
        return self.context.merge(x.reshape(-1, x.shape[-1])).reshape(
            *x.shape[:-2], -1, x.shape[-1]
        )

    def restore(self, x):
        if not len(self.context.left):
            return x
        out = x.new_empty((len(self.context.inverse), x.shape[-1]))
        y = unmerge_spatiotemporal_tokens(x.reshape(-1, x.shape[-1]), self.context, out=out)
        return y.reshape(*x.shape[:-2], -1, x.shape[-1])


@dataclass(frozen=True)
class TokenMergePolicy:
    ratio: float

    def __post_init__(self):
        if type(self.ratio) not in (int, float) or not 0 < self.ratio <= 0.5:
            raise ValueError("Static patch merging requires a ratio in (0, 0.5]")

    def packed(self, coords, video_mask, boundaries, permutation):
        samples = torch.bucketize(
            torch.arange(len(coords), device=coords.device), boundaries[1:], right=True
        )
        spec = TokenMergeFamilySpec(
            video_mask[permutation], samples[permutation], coords[permutation, :3]
        )
        return TokenMergePlan(_plan(spec, self.ratio, coords.device), RoutingReplayBuffer())

    def grid(self, grid, text_lengths, device, keep=None):
        axes = [torch.arange(size, device=device) for size in grid]
        coords = torch.cartesian_prod(*axes)
        parts, masks, samples = [], [], []
        for sample, length in enumerate(text_lengths):
            video = coords if keep is None else coords[keep[sample] if keep.ndim == 2 else keep]
            count = len(video) + length
            parts.append(torch.cat((video, coords.new_zeros(length, 3))))
            masks.append(torch.arange(count, device=device) < len(video))
            samples.append(coords.new_full((count,), sample))
        spec = TokenMergeFamilySpec(torch.cat(masks), torch.cat(samples), torch.cat(parts))
        uniform = keep is not None and keep.ndim == 2 and len(samples) > 1
        if uniform and len({len(part) for part in parts}) != 1:
            raise ValueError("Batched token merging requires equal input lengths")
        return TokenMergePlan(_plan(spec, self.ratio, device, uniform=uniform), RoutingReplayBuffer())
