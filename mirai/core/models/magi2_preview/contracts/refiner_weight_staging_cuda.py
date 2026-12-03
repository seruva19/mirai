"""CUDA replay contract for staged native refiner layers.

This isolates weight staging with a small deterministic dense attention backend
and an identity rotary operation. It is not a full refiner or attention probe.
"""

from __future__ import annotations

import copy

import torch

from mirai.core.models.magi2_preview.contracts.refiner_weight_staging_cpu import _model


class _DenseAttention:
    def execute_dense(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        factor = q.shape[2] // k.shape[2]
        k = k.repeat_interleave(factor, dim=2)
        v = v.repeat_interleave(factor, dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) / q.shape[-1] ** 0.5
        return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), v.float()).squeeze(0).to(q.dtype)


def _must_raise(action, error_type: type[Exception], text: str) -> None:
    try:
        action()
    except error_type as error:
        if text not in str(error):
            raise AssertionError(f"Expected {text!r}, got {error!s}") from error
    else:
        raise AssertionError(f"Expected {error_type.__name__} containing {text!r}")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("The MAGI-2 refiner weight staging contract requires CUDA.")
    from mirai.core.models.magi2_preview.refiner_weight_staging import (
        Magi2RefinerWeightStaging, describe_refiner_weight_layout,
    )
    from mirai.core.training.residency.device_residency import DeviceResidencyPlanner
    from mirai.core.training.residency.unified_paged_pool import UnifiedPagedPool

    torch.manual_seed(1107)
    device = torch.device("cuda", torch.cuda.current_device())
    model = _model()
    from mirai.vendors.magi2_preview.model import magi2_refiner as native

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.03)
    resident = copy.deepcopy(model).to(device)
    backend = _DenseAttention()
    for candidate in (model, resident):
        for layer in candidate.block.layers:
            layer.attention._mirai_refiner_dense_attention_backend = backend
    native.apply_rotary_emb = lambda value, cosine, sine: value
    layout = describe_refiner_weight_layout(model)
    capacity = ((layout.slot_bytes + 255) // 256) * 256
    planner = DeviceResidencyPlanner(capacity)
    pool = UnifiedPagedPool(planner=planner, owner="refiner-staging-contract", capacity_bytes=capacity,
                            page_bytes=256, device=device)
    owner_stream = torch.cuda.Stream(device=device)
    owner_stream.wait_stream(torch.cuda.current_stream(device))
    _must_raise(lambda: Magi2RefinerWeightStaging(
        model, pool, stream=owner_stream, source_epoch=7, max_pinned_bytes=layout.pinned_bytes - 1,
    ), MemoryError, "host byte limit")
    assert pool.snapshot()["workspace_bytes"] == 0
    binding = Magi2RefinerWeightStaging(model, pool, stream=owner_stream, source_epoch=7,
                                       max_pinned_bytes=layout.pinned_bytes)
    try:
        assert binding.host_bytes == layout.pinned_bytes
        assert binding.device_bytes == capacity
        slot = binding._staging
        assert slot._device_fields[2] is slot._device_fields[3]
        slot_addresses = tuple(tuple(value.data_ptr() for value in fields) for fields in slot._device_fields)
        original = tuple((id(value), value.data_ptr()) for value in model.parameters())
        with torch.no_grad(), torch.cuda.stream(owner_stream):
            tokens = 6
            modalities = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.int32, device=device)
            dispatcher = native.ModalityDispatcher(modalities, 3)
            permute, inverse = dispatcher.permute_mapping, dispatcher.inv_permute_mapping
            x = torch.zeros(tokens, 64, dtype=torch.float32, device=device)
            rope = torch.zeros(tokens, 32, dtype=torch.float32, device=device)

            def execute_staged():
                value = x
                outputs = []
                for index in range(len(model.block.layers)):
                    value = binding.stage(index, value, rope, permute, inverse, None, None,
                                          dispatcher, [tokens])
                    outputs.append(value)
                return tuple(outputs)

            binding.capture(execute_staged, inputs=(x, rope, permute, inverse), source_epoch=7)
            assert slot._sequence == [0, 1, 2, 3]
            assert tuple((id(value), value.data_ptr()) for value in model.parameters()) == original
            _must_raise(lambda: binding.replay(source_epoch=8), ValueError, "epoch")
            results = []
            for _ in range(2):
                x.copy_(torch.randn_like(x))
                actual = binding.replay(source_epoch=7)
                value = x
                expected = []
                for layer in resident.block.layers:
                    value = layer(value, rope, permute, inverse, None, None, dispatcher, [tokens])
                    expected.append(value)
                results.append((actual, tuple(expected)))
                assert tuple(tuple(value.data_ptr() for value in fields) for fields in slot._device_fields) == slot_addresses
                assert tuple((id(value), value.data_ptr()) for value in model.parameters()) == original
            owner_stream.synchronize()
            for actual, expected in results:
                for actual_layer, expected_layer in zip(actual, expected, strict=True):
                    torch.testing.assert_close(actual_layer, expected_layer, rtol=2e-2, atol=1e-2)
            assert not torch.equal(results[0][0][-1], results[1][0][-1])
            handle = model.block.layers[0].register_forward_hook(lambda module, args, output: None)
            try:
                _must_raise(lambda: binding.replay(source_epoch=7), RuntimeError, "changed")
            finally:
                handle.remove()
            model.block.layers[0].attention.pre_norm.weight.add_(1)
            _must_raise(lambda: binding.replay(source_epoch=7), RuntimeError, "source changed")
        with torch.no_grad():
            _must_raise(lambda: binding.replay(source_epoch=7), RuntimeError, "owning CUDA stream")
    finally:
        binding.close()
    assert pool.snapshot()["workspace_bytes"] == 0

    # A callback exception after staging still drains transfers and restores the
    # real CPU Parameters before the lease is released.
    failed = Magi2RefinerWeightStaging(model, pool, stream=owner_stream, source_epoch=8,
                                      max_pinned_bytes=layout.pinned_bytes)
    original = tuple((id(value), value.data_ptr()) for value in model.parameters())
    try:
        with torch.no_grad(), torch.cuda.stream(owner_stream):
            def invalid():
                return (failed.stage(0, x, unknown_argument=True),)

            _must_raise(lambda: failed.capture(invalid, inputs=(x,), source_epoch=8), TypeError, "unknown_argument")
            assert tuple((id(value), value.data_ptr()) for value in model.parameters()) == original
    finally:
        failed.close()
    assert pool.snapshot()["workspace_bytes"] == 0
    pool.close()
    assert planner.snapshot()["reserved_bytes"] == 0
    print("MAGI-2 refiner dense staging CUDA replay contract passed")


if __name__ == "__main__":
    main()
