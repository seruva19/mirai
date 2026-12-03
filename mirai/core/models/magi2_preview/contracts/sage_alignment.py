"""Contracts for aligning native MAGI-2 packed media writes."""

from dataclasses import replace

import pytest
import torch

from mirai.core.models.base import BasePipeline
from mirai.core.models.magi2_preview.pipeline import Magi2PreviewPipeline
from mirai.core.models.magi2_preview.sage_alignment import (
    Magi2SagePackedWrite,
    pair_magi2_sage_media_writes,
)
from mirai.core.training.policies.sage_cfg_alignment import SageCfgAlignmentPolicy, sage_alignment_loss
from mirai.vendors.magi2_preview.common.magi2_config import DataProxyConfig
from mirai.vendors.magi2_preview.infra.distributed import psm
from mirai.vendors.magi2_preview.model.magi2_preview import ModalityDispatcher
from mirai.vendors.magi2_preview.pipeline.preview_data_proxy import Magi2DataProxy, ModelInput


def _native_write(text_lengths):
    proxy = Magi2DataProxy(DataProxyConfig(time_channel_dim=0))
    batch = len(text_lengths)
    model_input = ModelInput(
        x_t=torch.ones(batch, 1, 1, 1, 2),
        audio_x_t=torch.ones(batch, 2, 1),
        audio_feat_len=torch.full((batch,), 2, dtype=torch.long),
        txt_feat=torch.ones(batch, max(text_lengths), 3),
        txt_feat_len=torch.tensor(text_lengths, dtype=torch.long),
        t=torch.full((batch,), .5),
    )
    tokens, coordinates, mapping, varlen, _time = proxy.process_input(model_input)
    dispatcher = ModalityDispatcher(mapping, 3)
    original = torch.arange(tokens.shape[0] * 4, dtype=torch.float32).reshape(-1, 4) + 1
    values = dispatcher._permute(original).detach().requires_grad_()
    return Magi2SagePackedWrite(values, dispatcher, coordinates, varlen, mapping != 2, batch, 0), original


def test_native_packed_media_rows_pair_across_different_text_lengths():
    conditional, first = _native_write((1, 2))
    unconditional, second = _native_write((3, 1))
    first_media, second_media = pair_magi2_sage_media_writes(conditional, unconditional)
    torch.testing.assert_close(first_media, first[[0, 1, 2, 3, 5, 6, 7, 8]].unsqueeze(0))
    torch.testing.assert_close(second_media, second[[0, 1, 2, 3, 7, 8, 9, 10]].unsqueeze(0))


def test_native_pair_excludes_media_rows_marked_invalid():
    conditional, first = _native_write((1, 2))
    unconditional, second = _native_write((3, 1))
    first_valid, second_valid = conditional.valid_media.clone(), unconditional.valid_media.clone()
    first_valid[1] = second_valid[1] = False
    first_media, second_media = pair_magi2_sage_media_writes(
        replace(conditional, valid_media=first_valid), replace(unconditional, valid_media=second_valid)
    )
    torch.testing.assert_close(first_media, first[[0, 2, 3, 5, 6, 7, 8]].unsqueeze(0))
    torch.testing.assert_close(second_media, second[[0, 2, 3, 7, 8, 9, 10]].unsqueeze(0))


def test_packed_pair_preserves_unconditional_sage_gradients_only():
    conditional, _ = _native_write((1, 2))
    unconditional, _ = _native_write((3, 1))
    first, second = pair_magi2_sage_media_writes(conditional, unconditional)
    loss = sage_alignment_loss(first, second, split_factor=4, columns=torch.tensor([0]))
    loss.backward()
    assert conditional.values.grad is None
    assert unconditional.values.grad is not None
    selected = unconditional.dispatcher.permuted_modality_mapping != 2
    assert torch.isfinite(unconditional.values.grad).all()
    assert torch.count_nonzero(unconditional.values.grad[selected]) > 0
    assert torch.count_nonzero(unconditional.values.grad[~selected]) == 0


def test_native_pair_rejects_mismatched_media_coordinates():
    conditional, _ = _native_write((1, 2))
    unconditional, _ = _native_write((3, 1))
    coordinates = unconditional.coordinates.clone()
    coordinates[0, 0] += 1
    with pytest.raises(ValueError, match="layouts do not match"):
        pair_magi2_sage_media_writes(conditional, replace(unconditional, coordinates=coordinates))


def test_native_pair_rejects_parallel_dispatch(monkeypatch):
    conditional, _ = _native_write((1, 2))
    unconditional, _ = _native_write((3, 1))
    monkeypatch.setattr(psm, "get_world_size", lambda dim: 2 if dim == "cp" else 1)
    with pytest.raises(ValueError, match="single-device"):
        pair_magi2_sage_media_writes(conditional, unconditional)


@pytest.mark.parametrize("corruption", ("padding", "boundaries", "query_key", "order", "permutation", "mask"))
def test_native_pair_rejects_unsupported_packed_metadata(corruption):
    conditional, _ = _native_write((1, 2))
    unconditional, _ = _native_write((3, 1))
    if corruption == "padding":
        unconditional = replace(unconditional, pad_size=1)
    elif corruption == "boundaries":
        unconditional = replace(unconditional, batch_size=1)
    elif corruption == "query_key":
        bad_key = unconditional.varlen.cu_seqlens_k.clone()
        bad_key[1] -= 1
        unconditional = replace(unconditional, varlen=replace(unconditional.varlen, cu_seqlens_k=bad_key))
    elif corruption == "order":
        mapping = unconditional.dispatcher.modality_mapping.clone()
        mapping[2], mapping[4] = mapping[4].clone(), mapping[2].clone()
        unconditional = replace(unconditional, dispatcher=ModalityDispatcher(mapping, 3))
    elif corruption == "permutation":
        dispatcher = ModalityDispatcher(unconditional.dispatcher.modality_mapping, 3)
        dispatcher.inv_permute_mapping = torch.zeros_like(dispatcher.inv_permute_mapping)
        unconditional = replace(unconditional, dispatcher=dispatcher)
    else:
        unconditional = replace(unconditional, valid_media=torch.ones_like(unconditional.valid_media))
    with pytest.raises(ValueError):
        pair_magi2_sage_media_writes(conditional, unconditional)


def test_native_proxy_pairs_official_zero_token_context():
    conditional, _ = _native_write((3,))
    unconditional, _ = _native_write((0,))
    first, second = pair_magi2_sage_media_writes(conditional, unconditional)
    assert first.shape == second.shape == (1, 4, 4)
    assert not bool((unconditional.dispatcher.modality_mapping == 2).any())


def test_magi2_sage_runtime_requires_training_configuration():
    assert Magi2PreviewPipeline.sage_alignment_layers is BasePipeline.sage_alignment_layers
    pipeline = Magi2PreviewPipeline.__new__(Magi2PreviewPipeline)
    policy = SageCfgAlignmentPolicy(weight=.1, split_factor=4, epsilon=1e-12, empty_value=0.)
    with pytest.raises(ValueError, match="training configuration"):
        policy.configure_pipeline(pipeline)
