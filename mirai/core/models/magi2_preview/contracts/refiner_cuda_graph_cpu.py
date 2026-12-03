"""CPU source contract for MAGI-2 refiner CUDA-graph support utilities.

This contract does not capture CUDA work. It proves the capture-safe post
adapter indexing rewrite against the released boolean-mask implementation on a
small dense refiner, pins typed option parsing/rejection, and checks that the
memory report keeps exact, measured, and estimated terms distinct.
"""

from __future__ import annotations

import torch

from mirai.core.models.magi2_preview.contracts.refiner_weight_staging_cpu import _model


def _must_raise(action, error_type: type[Exception], text: str) -> None:
    try:
        action()
    except error_type as error:
        if text not in str(error):
            raise AssertionError(f"Expected {text!r}, got {error!s}") from error
    else:
        raise AssertionError(f"Expected {error_type.__name__} containing {text!r}")


def main() -> None:
    from mirai.core.models.magi2_preview.refiner import Magi2Refiner
    from mirai.core.models.magi2_preview.refiner_cuda_graph import (
        Magi2RefinerGraphMemory,
        Magi2RefinerGraphMode,
        _post_adapter_static_indices,
        _reachable_tensor_bytes,
        parse_refiner_cuda_graph_mode,
    )
    from mirai.vendors.magi2_preview.model.magi2_refiner import Modality

    assert parse_refiner_cuda_graph_mode("off") is Magi2RefinerGraphMode.OFF
    assert parse_refiner_cuda_graph_mode("staged") is Magi2RefinerGraphMode.STAGED
    assert parse_refiner_cuda_graph_mode("resident") is Magi2RefinerGraphMode.RESIDENT
    _must_raise(lambda: parse_refiner_cuda_graph_mode("auto"), ValueError, "refiner_cuda_graph")
    _must_raise(lambda: parse_refiner_cuda_graph_mode(3), ValueError, "refiner_cuda_graph")

    class _Config:
        path = "preview"
        params = type("Params", (), {"family_params": {}})()

    _must_raise(
        lambda: Magi2Refiner(
            _Config(), config_path="unused", weight_quantization="fp8", cuda_graph="staged"
        ),
        ValueError,
        "compressed refiner weights",
    )

    model = _model()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.03)
    model.eval()
    tokens = 9
    hidden = int(model.config.hidden_size)
    generator = torch.Generator().manual_seed(27)
    value = torch.randn(tokens, hidden, generator=generator)
    modality = torch.tensor(
        [int(Modality.VIDEO)] * 6 + [int(Modality.TEXT)] * 3,
        dtype=torch.int64,
    )
    video_mask = modality == int(Modality.VIDEO)
    audio_mask = modality == int(Modality.AUDIO)
    video_indices = torch.nonzero(video_mask, as_tuple=False).reshape(-1)
    audio_indices = torch.nonzero(audio_mask, as_tuple=False).reshape(-1)
    with torch.no_grad():
        expected = model.post_adapter(value, video_mask, audio_mask)
        actual = _post_adapter_static_indices(
            model.post_adapter, value, video_indices, audio_indices
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    shared = torch.empty(4, 4)
    first = shared[:2]
    second = shared[2:]
    # Exact accounting intentionally uses tensor storage identity, so views of
    # one backing storage are counted once rather than as independent tensors.
    assert _reachable_tensor_bytes(first, first) == first.untyped_storage().nbytes()
    assert _reachable_tensor_bytes((first, second)) == shared.untyped_storage().nbytes()

    report = Magi2RefinerGraphMemory(
        weight_staging_pinned_bytes=10,
        weight_staging_device_logical_bytes=9,
        weight_staging_device_padded_bytes=16,
        fixed_input_logical_bytes=2,
        fixed_metadata_logical_bytes=3,
        fixed_output_logical_bytes=4,
        measured_allocator_allocated_delta_bytes=30,
        measured_allocator_reserved_delta_bytes=40,
        estimated_workspace_bytes=31,
        capture_count=2,
    ).as_dict()
    assert report["weight_staging_pinned_bytes"] == 10
    assert report["weight_staging_device_padded_bytes"] == 16
    assert report["measured_allocator_reserved_delta_bytes"] == 40
    assert report["estimated_workspace_bytes"] == 31
    assert report["capture_count"] == 2
    assert set(report) == {
        "weight_staging_pinned_bytes",
        "weight_staging_device_logical_bytes",
        "weight_staging_device_padded_bytes",
        "resident_weight_logical_bytes",
        "fixed_input_logical_bytes",
        "fixed_metadata_logical_bytes",
        "fixed_output_logical_bytes",
        "measured_allocator_allocated_delta_bytes",
        "measured_allocator_reserved_delta_bytes",
        "estimated_workspace_bytes",
        "capture_count",
    }
    print("MAGI-2 refiner CUDA graph CPU source contract passed")


if __name__ == "__main__":
    main()
