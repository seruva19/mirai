"""Pair corresponding packed MAGI-2 media writes for SAGE alignment."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mirai.vendors.magi2_preview.infra.distributed import psm
from mirai.vendors.magi2_preview.model.magi2_preview import (
    Modality,
    ModalityDispatcher,
    VarlenHandler,
)


@dataclass(frozen=True)
class Magi2SagePackedWrite:
    """One complete MoE write and its original packed-token metadata.

    The write is in modality-permuted order; coordinates and sequence
    boundaries retain their original per-sample order.  The mask identifies
    valid media tokens in that same order.  Callers must establish its source
    and that both forwards used the same noisy media and timestep.
    """

    values: torch.Tensor
    dispatcher: ModalityDispatcher
    coordinates: torch.Tensor
    varlen: VarlenHandler
    valid_media: torch.Tensor
    batch_size: int
    pad_size: int


def _media_rows(write: Magi2SagePackedWrite) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    values, dispatcher = write.values, write.dispatcher
    if not isinstance(values, torch.Tensor) or values.ndim != 2 or not values.is_floating_point():
        raise ValueError("MAGI-2 SAGE requires a floating [packed tokens, hidden] write.")
    tokens = int(values.shape[0])
    if tokens == 0 or int(values.shape[1]) == 0:
        raise ValueError("MAGI-2 SAGE requires nonempty packed writes.")
    if type(dispatcher) is not ModalityDispatcher or dispatcher.num_modalities != 3:
        raise ValueError("MAGI-2 SAGE requires the native three-modality dispatcher.")
    if type(write.varlen) is not VarlenHandler:
        raise ValueError("MAGI-2 SAGE requires native variable-length metadata.")
    if (type(write.batch_size) is not int or write.batch_size < 1
            or type(write.pad_size) is not int or write.pad_size != 0
            or psm.get_world_size("cp") != 1 or psm.get_world_size("ep") != 1):
        raise ValueError("MAGI-2 SAGE requires an unpadded single-device batch.")

    mapping = dispatcher.modality_mapping
    permutation = dispatcher.permute_mapping
    inverse = dispatcher.inv_permute_mapping
    permuted_mapping = dispatcher.permuted_modality_mapping
    for item in (mapping, permutation, inverse, permuted_mapping):
        if (not isinstance(item, torch.Tensor) or item.shape != (tokens,)
                or item.device != values.device or item.dtype not in (torch.int32, torch.int64)):
            raise ValueError("MAGI-2 SAGE dispatcher metadata does not match the write.")
    if permutation.dtype != torch.long or inverse.dtype != torch.long:
        raise ValueError("MAGI-2 SAGE requires int64 dispatcher indices.")
    expected = torch.arange(tokens, device=values.device)
    if (not torch.equal(torch.sort(permutation).values, expected)
            or not torch.equal(torch.sort(inverse).values, expected)
            or not torch.equal(permutation.index_select(0, inverse), expected)
            or not torch.equal(permuted_mapping, mapping.index_select(0, permutation))):
        raise ValueError("MAGI-2 SAGE dispatcher permutation is inconsistent.")
    if bool(((mapping < int(Modality.VIDEO)) | (mapping > int(Modality.TEXT))).any()):
        raise ValueError("MAGI-2 SAGE encountered an unsupported modality.")

    valid = write.valid_media
    if (not isinstance(valid, torch.Tensor) or valid.shape != (tokens,)
            or valid.device != values.device or valid.dtype != torch.bool
            or bool((valid & (mapping == int(Modality.TEXT))).any())):
        raise ValueError("MAGI-2 SAGE requires an explicit packed-media validity mask.")
    coords = write.coordinates
    if (not isinstance(coords, torch.Tensor) or coords.shape != (tokens, 9)
            or coords.device != values.device or not coords.is_floating_point()
            or not bool(torch.isfinite(coords).all())):
        raise ValueError("MAGI-2 SAGE requires finite native token coordinates.")
    q, k = write.varlen.cu_seqlens_q, write.varlen.cu_seqlens_k
    for offsets in (q, k):
        if (not isinstance(offsets, torch.Tensor) or offsets.shape != (write.batch_size + 1,)
                or offsets.device != values.device or offsets.dtype not in (torch.int32, torch.int64)):
            raise ValueError("MAGI-2 SAGE requires per-sample packed boundaries.")
    if not torch.equal(q, k):
        raise ValueError("MAGI-2 SAGE requires identical query and key boundaries.")
    boundaries = q.detach().cpu().tolist()
    lengths = [end - start for start, end in zip(boundaries, boundaries[1:])]
    if (boundaries[0] != 0 or boundaries[-1] != tokens or any(length <= 0 for length in lengths)
            or write.varlen.max_seqlen_q != max(lengths) or write.varlen.max_seqlen_k != max(lengths)):
        raise ValueError("MAGI-2 SAGE packed boundaries do not cover the batch.")

    selected = []
    layouts = []
    for start, end in zip(boundaries, boundaries[1:]):
        sample_mapping = mapping[start:end]
        if (int(sample_mapping[0]) != int(Modality.VIDEO)
                or bool((sample_mapping[1:] < sample_mapping[:-1]).any())):
            raise ValueError("MAGI-2 SAGE supports video, audio, text token order only.")
        sample_valid = valid[start:end]
        if not bool(((sample_mapping == int(Modality.VIDEO)) & sample_valid).any()):
            raise ValueError("MAGI-2 SAGE requires a valid video token in every sample.")
        rows = torch.nonzero(sample_valid, as_tuple=False).flatten() + start
        selected.append(rows)
        layouts.append((mapping.index_select(0, rows), coords.index_select(0, rows)))
    original_rows = torch.cat(selected)
    return values.index_select(0, inverse.index_select(0, original_rows)), layouts


def pair_magi2_sage_media_writes(
    conditional: Magi2SagePackedWrite, unconditional: Magi2SagePackedWrite
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aligned [1, media tokens, hidden] writes, excluding text rows.

    Text lengths may differ; media layouts must agree per sample.  This checks
    token identity by modality and native coordinates, not media input equality.
    """
    if not isinstance(conditional, Magi2SagePackedWrite) or not isinstance(unconditional, Magi2SagePackedWrite):
        raise TypeError("MAGI-2 SAGE requires two packed-write descriptors.")
    first, first_layout = _media_rows(conditional)
    second, second_layout = _media_rows(unconditional)
    if (first.device != second.device or first.dtype != second.dtype
            or first.shape != second.shape or len(first_layout) != len(second_layout)):
        raise ValueError("MAGI-2 SAGE paired media writes must have matching shapes and devices.")
    for (first_modes, first_coords), (second_modes, second_coords) in zip(first_layout, second_layout):
        if not torch.equal(first_modes, second_modes) or not torch.equal(first_coords, second_coords):
            raise ValueError("MAGI-2 SAGE paired media token layouts do not match.")
    return first.unsqueeze(0), second.unsqueeze(0)
